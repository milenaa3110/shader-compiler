#!/usr/bin/env python3
"""Translate a shader-language source (.src) into plain Vulkan GLSL 4.50 with
the same interface, so glslang can compile the same shader for the same
Vulkan host (the IP1 GLSL baseline).

The bodies are already GLSL; what differs, and what this rewrites:
  - `#` comments                     -> `//`
  - `@entry @stage(...) fn T f(...)` -> `T f(...)` (attributes dropped)
  - stage in/out without a location  -> layout(location = N), N counted in
                                        declaration order per direction, a
                                        matrix taking one slot per column
                                        (integer fragment inputs get `flat`)
  - non-opaque uniforms              -> members of one push-constant block,
                                        explicit offsets with the compiler's
                                        rules (vec3 takes 16 bytes)
  - samplers                         -> set 0, positional binding counter in
                                        declaration order; an explicit
                                        binding is kept and does not advance it
  - `buffer T name[]`                -> std430 block { T name[]; }, own
                                        positional counter
  - gl_VertexID / gl_InstanceID      -> gl_VertexIndex / gl_InstanceIndex
  - gl_Position (vertex)             -> written through a private vec4 and
                                        converted once at the end of main from
                                        GL to Vulkan clip space as the compiler
                                        does: (x, -y, (z + w) / 2, w)
These are the rules of src/mlir/ShaderToSPIRV.cpp buildInterface();
build_bundle.py checks the result against the compiler's own .spv.

  Usage: python3 src_to_glsl.py < in.src > out.glsl
"""
import re
import sys

SCALAR = {"float": 4, "int": 4, "uint": 4}


def push_layout(t):
    """(size, align) of a push-constant member, ShaderToSPIRV pushLayout()."""
    if t in SCALAR:
        return SCALAR[t], SCALAR[t]
    m = re.fullmatch(r"[iu]?vec([234])", t)
    if m:
        n = int(m[1])
        sz = (4 if n == 3 else n) * 4
        return sz, sz
    m = re.fullmatch(r"mat([234])(?:x([234]))?", t)
    if m:
        cols, rows = int(m[1]), int(m[2] or m[1])
        stride = (4 if rows == 3 else rows) * 4
        return cols * stride, stride
    raise SystemExit(f"src_to_glsl: no push-constant layout for uniform type '{t}'")


def location_slots(t):
    m = re.fullmatch(r"mat([234])(?:x[234])?", t)
    return int(m[1]) if m else 1


def top_level_chunks(text):
    """Splits the source into top-level statements: a chunk ends at ';' or at
    the '}' closing a depth-0 brace group (function, struct body + ';')."""
    chunks, depth, start, i = [], 0, 0, 0
    while i < len(text):
        c = text[i]
        if text.startswith("//", i):
            # A comment may hold ';' or braces: skip to its end of line.
            nl = text.find("\n", i)
            i = len(text) if nl < 0 else nl
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                # struct S { ... };  keeps its semicolon in the same chunk
                j = i + 1
                while j < len(text) and text[j] in " \t":
                    j += 1
                end = j + 1 if j < len(text) and text[j] == ";" else i + 1
                chunks.append(text[start:end])
                start = i = end
                continue
        elif c == ";" and depth == 0:
            chunks.append(text[start:i + 1])
            start = i + 1
        i += 1
    chunks.append(text[start:])
    return chunks


def translate(src):
    text = src.replace("#", "//")
    stage_m = re.search(r"@stage\(\s*(vertex|fragment|compute)\s*\)", text)
    if not stage_m:
        raise SystemExit("src_to_glsl: no @stage(...)")
    stage = stage_m[1]
    if stage == "compute":
        raise SystemExit("src_to_glsl: compute shaders are not needed by IP1")

    in_loc = out_loc = binding = ssbo_binding = 0
    push = []         # (type, name, offset)
    offset = 0
    out = []
    entry = None
    for chunk in top_level_chunks(text):
        # Leading comments/blank lines stay where they are.
        body = re.sub(r"^(\s*(//[^\n]*)?\n)*", "", chunk)
        lead = chunk[:len(chunk) - len(body)]
        s = re.sub(r"\s+", " ", re.sub(r"//[^\n]*", "", body)).strip()
        lay = {}
        m = re.match(r"layout\s*\(([^)]*)\)\s*(.*)", s, re.S)
        if m:
            for q in m[1].split(","):
                k, _, v = q.partition("=")
                if v.strip():
                    lay[k.strip()] = int(v)
            s = m[2]
        m_io = re.fullmatch(r"(flat )?(in|out) (\w+) (\w+)\s*;", s)
        m_uni = re.fullmatch(r"uniform (\w+) (\w+)\s*;", s)
        m_buf = re.fullmatch(r"((?:readonly|writeonly) )?(?:buffer )?(\w+) (\w+)\s*\[\s*\]\s*;", s) \
            if s.startswith(("readonly", "writeonly", "buffer")) else None
        if m_io:
            flat, direction, t, name = m_io.groups()
            if direction == "in":
                loc = lay.get("location", in_loc)
                if "location" not in lay:
                    in_loc += location_slots(t)
                if stage == "fragment" and re.fullmatch(r"(u?int|[iu]vec[234])", t):
                    flat = "flat "
            else:
                loc = lay.get("location", out_loc)
                if "location" not in lay:
                    out_loc += location_slots(t)
            out.append(f"{lead}layout(location = {loc}) {flat or ''}{direction} {t} {name};")
        elif m_uni and m_uni[1].startswith(("sampler", "texture", "image")):
            t, name = m_uni.groups()
            if t.startswith("image"):
                raise SystemExit("src_to_glsl: storage images are not needed by IP1")
            b = lay["binding"] if "binding" in lay else binding
            if "binding" not in lay:
                binding += 1
            out.append(f"{lead}layout(set = 0, binding = {b}) uniform {t} {name};")
        elif m_uni:
            t, name = m_uni.groups()
            size, align = push_layout(t)
            offset = (offset + align - 1) // align * align
            push.append((t, name, offset))
            offset += size
            out.append(lead.rstrip("\n") + ("\n" if lead.strip() else ""))
        elif m_buf:
            ro, t, name = m_buf.groups()
            b = lay["binding"] if "binding" in lay else ssbo_binding
            if "binding" not in lay:
                ssbo_binding += 1
            out.append(f"{lead}layout(std430, set = 0, binding = {b}) {ro or ''}buffer SSBO_{name} {{ {t} {name}[]; }};")
        elif "@" in s or s.startswith("fn "):
            fn = re.sub(r"(@\w+(\([^)]*\))?\s*)+", "", body)
            fn = re.sub(r"^\s*fn\s+", "", fn)
            if "@entry" in body:
                entry = re.match(r"\s*\w+\s+(\w+)\s*\(", fn)[1]
                if stage == "vertex":
                    fn = re.sub(r"\b" + entry + r"\s*\(", "_src_" + entry + "(", fn, count=1)
            out.append(lead + fn)
        else:
            out.append(chunk)
    if not entry:
        raise SystemExit("src_to_glsl: no @entry function")

    glsl = "".join(out)
    glsl = re.sub(r"\bgl_VertexID\b", "gl_VertexIndex", glsl)
    glsl = re.sub(r"\bgl_InstanceID\b", "gl_InstanceIndex", glsl)
    head = ["#version 450", f"// Generated by test/bench/ip1/src_to_glsl.py ({stage} stage)."]
    if push:
        head.append("layout(push_constant) uniform PushConstants {")
        head += [f"    layout(offset = {o}) {t} {n};" for t, n, o in push]
        head.append("};")
    tail = ""
    if stage == "vertex":
        glsl = re.sub(r"\bgl_Position\b", "_src_Position", glsl)
        head.append("vec4 _src_Position = vec4(0.0);  // GL clip space, converted at the end of main")
        tail = (f"\nvoid {entry}() {{\n    _src_{entry}();\n"
                "    gl_Position = vec4(_src_Position.x, -_src_Position.y,\n"
                "                       (_src_Position.z + _src_Position.w) * 0.5, _src_Position.w);\n}\n")
    return "\n".join(head) + "\n" + glsl.rstrip() + "\n" + tail


if __name__ == "__main__":
    sys.stdout.write(translate(sys.stdin.read()))
