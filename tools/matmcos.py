"""Read MATLAB v5 .mat files including classdef (MCOS) objects, using only numpy.

MATLAB stores classdef objects as opaque references into a hidden
"subsystem" block (__function_workspace__). This module parses that block
(format reverse-engineered; see the comments in decode_mcos) and returns
objects as Python dicts with a '__class__' key, so the BPL Library can be
exported for the C++ port.
"""
import struct
import zlib

import numpy as np

MI = {1: 'i1', 2: 'u1', 3: '<i2', 4: '<u2', 5: '<i4', 6: '<u4', 7: '<f4', 9: '<f8', 12: '<i8', 13: '<u8',
      16: 'utf8', 17: 'utf16', 18: 'utf32'}
MX_CELL, MX_STRUCT, MX_OBJECT, MX_CHAR, MX_SPARSE = 1, 2, 3, 4, 5
MX_OPAQUE = 17
NUMCLS = {6: np.float64, 7: np.float32, 8: np.int8, 9: np.uint8, 10: np.int16, 11: np.uint16, 12: np.int32,
          13: np.uint32, 14: np.int64, 15: np.uint64}


class Opaque:
    def __init__(self, name, tsys, cls, data):
        self.name, self.tsys, self.cls, self.data = name, tsys, cls, data

    def __repr__(self):
        return f"Opaque({self.tsys}:{self.cls})"


def read_tag(b, p):
    t, n = struct.unpack_from('<II', b, p)
    if t >> 16:  # small data element
        return t & 0xFFFF, t >> 16, p + 4, p + 8
    return t, n, p + 8, p + 8 + ((n + 7) // 8) * 8


def read_data(b, p):
    t, n, ds, nxt = read_tag(b, p)
    raw = b[ds:ds + n]
    if t in (16,):
        return t, raw.decode('utf8'), nxt
    if t in (17,):
        return t, raw.decode('utf16'), nxt
    return t, np.frombuffer(raw, dtype=MI[t]).copy(), nxt


def read_element(b, p):
    t, n, ds, nxt = read_tag(b, p)
    if t == 15:  # miCOMPRESSED
        raw = zlib.decompress(b[ds:ds + n])
        v, _ = read_element(raw, 0)
        return v, ds + n
    if t == 14:
        return read_matrix(b[ds:ds + n]), nxt
    _, v, nxt = read_data(b, p)
    return v, nxt


def read_matrix(b):
    if len(b) == 0:
        return np.zeros((0, 0))
    p = 0
    _, flags, p = read_data(b, p)
    cls = int(flags[0]) & 0xFF
    is_complex = bool(int(flags[0]) & 0x800)
    is_logical = bool(int(flags[0]) & 0x200)
    if cls == MX_OPAQUE:
        _, name, p = read_data(b, p)
        _, tsys, p = read_data(b, p)
        _, clsname, p = read_data(b, p)
        data, p = read_element(b, p)
        s = lambda a: bytes(a.astype(np.uint8)).decode('latin1')
        return Opaque(s(name), s(tsys), s(clsname), data)
    _, dims, p = read_data(b, p)
    dims = tuple(int(x) for x in dims)
    _, name, p = read_data(b, p)
    numel = int(np.prod(dims))
    if cls == MX_CELL:
        out = np.empty(numel, dtype=object)
        for i in range(numel):
            out[i], p = read_element(b, p)
        return out.reshape(dims, order='F')
    if cls in (MX_STRUCT, MX_OBJECT):
        clsname = None
        if cls == MX_OBJECT:
            _, cn, p = read_data(b, p)
            clsname = bytes(cn.astype(np.uint8)).decode('latin1')
        _, fl, p = read_data(b, p)
        flen = int(fl[0])
        _, fn, p = read_data(b, p)
        fn = bytes(fn.astype(np.uint8))
        names = [fn[i:i + flen].split(b'\0')[0].decode() for i in range(0, len(fn), flen)]
        out = np.empty(numel, dtype=object)
        for i in range(numel):
            rec = {}
            for f in names:
                rec[f], p = read_element(b, p)
            if clsname:
                rec['__class__'] = clsname
            out[i] = rec
        return out.reshape(dims, order='F')
    if cls == MX_SPARSE:
        _, ir, p = read_data(b, p)
        _, jc, p = read_data(b, p)
        _, pr, p = read_data(b, p)
        m, n = dims
        dense = np.zeros((m, n))
        for j in range(n):
            for k in range(jc[j], jc[j + 1]):
                dense[ir[k], j] = pr[k]
        return dense
    _, re, p = read_data(b, p)
    if cls == MX_CHAR:
        if isinstance(re, str):
            return re
        arr = re.reshape(dims, order='F')
        return ''.join(chr(c) for c in arr.T.ravel()) if arr.ndim == 2 and arr.shape[0] <= 1 else \
            [''.join(chr(c) for c in row) for row in arr]
    arr = re.astype(NUMCLS.get(cls, re.dtype))
    if is_complex:
        _, im, p = read_data(b, p)
        arr = arr + 1j * im
    arr = arr.reshape(dims, order='F')
    if is_logical:
        arr = arr.astype(bool)
    return arr


def read_mat(path):
    with open(path, 'rb') as f:
        b = f.read()
    subsys_off = struct.unpack_from('<Q', b, 116)[0]
    p = 128
    out = {}
    while p < len(b):
        t, n, ds, nxt = read_tag(b, p)
        if t == 15:
            raw = zlib.decompress(b[ds:ds + n])
            rb = raw[8:8 + struct.unpack_from('<I', raw, 4)[0]]
            name = _matrix_name(rb)
            val = read_matrix(rb)
            p = ds + n
        else:
            rb = b[ds:ds + n]
            name = _matrix_name(rb)
            val = read_matrix(rb)
            p = nxt
        out[name] = val
    if subsys_off and subsys_off not in (0x2020202020202020,):
        ws = out.pop('', None)
        if ws is not None and isinstance(ws, np.ndarray) and ws.dtype == np.uint8:
            sub = parse_subsystem(ws.tobytes())
            out = {k: resolve(v, sub) for k, v in out.items()}
    return out


def _matrix_name(b):
    p = 0
    _, flags, p = read_data(b, p)
    cls = int(flags[0]) & 0xFF
    if cls == MX_OPAQUE:
        _, name, p = read_data(b, p)
    else:
        _, dims, p = read_data(b, p)
        _, name, p = read_data(b, p)
    return bytes(name.astype(np.uint8)).decode('latin1')


def parse_subsystem(b):
    # b: 0x0100 'IM' + 4 pad, then one miMATRIX struct with field 'MCOS'
    p = 8
    v, _ = read_element(b, p)
    rec = v.ravel()[0]
    fw = rec['MCOS']
    assert isinstance(fw, Opaque) and fw.cls == 'FileWrapper__'
    return decode_mcos(fw.data.ravel())


def decode_mcos(cells):
    """cells[0]: uint8 metadata; cells[1:]: property values; cells[-1]: class defaults.

    Metadata layout (little-endian uint32 unless noted):
      version, nstrings, then 8 segment offsets; strings (NUL-terminated) start at 40.
      seg1 [o0,o1): classes, 4 x uint32 (pkg_name_idx, cls_name_idx, 0, 0); entry 0 empty
      seg2 [o1,o2): property blocks of "type 1" objects
      seg3 [o2,o3): objects, 6 x uint32 (class_idx, 0, 0, type1_id, type2_id, dep_id); entry 0 empty
      seg4 [o3,o4): property blocks of "type 2" objects
      property block: nprops, then nprops x (name_idx, flag, value), padded to 8 bytes;
        flag 0: value is a string index (name), 1: value indexes cells, 2: value itself
    """
    meta = cells[0].tobytes() if isinstance(cells[0], np.ndarray) else bytes(cells[0])
    ver, nstr = struct.unpack_from('<II', meta, 0)
    offs = struct.unpack_from('<8I', meta, 8)
    names, p = [], 40
    for _ in range(nstr):
        e = meta.index(b'\0', p)
        names.append(meta[p:e].decode('latin1'))
        p = e + 1
    name = lambda i: names[i - 1] if i > 0 else ''

    classes = []
    for q in range(offs[0], offs[1], 16):
        pkg, cn, _, _ = struct.unpack_from('<4I', meta, q)
        classes.append((name(pkg) + '.' if pkg else '') + name(cn))

    def blocks(a, z):
        out, q = [], a
        while q < z:
            n = struct.unpack_from('<I', meta, q)[0]
            q += 4
            props = []
            for _ in range(n):
                props.append(struct.unpack_from('<3I', meta, q))
                q += 12
            q = (q + 7) // 8 * 8
            out.append(props)
        return out

    t1 = blocks(offs[1], offs[2])
    t2 = blocks(offs[3], offs[4])
    objs = []
    for q in range(offs[2], offs[3], 24):
        objs.append(struct.unpack_from('<6I', meta, q))
    defaults = cells[-1]
    return dict(names=names, name=name, classes=classes, t1=t1, t2=t2, objs=objs, cells=cells, defaults=defaults)


def _is_ref(v):
    # nested object references are stored as uint32 [0xDD000000, ndims, dims..., ids..., class]
    return (isinstance(v, np.ndarray) and v.dtype == np.uint32 and v.size >= 6
            and int(v.ravel()[0]) == 0xDD000000)


def resolve(v, sub, depth=0):
    if _is_ref(v):
        v = Opaque('', 'MCOS', '', v)
    if isinstance(v, Opaque) and v.tsys == 'MCOS':
        ref = v.data.ravel().astype(np.int64)
        # ref: [0xdd000000, ndims, dims..., object ids..., class id]
        nd = int(ref[1])
        dims = tuple(int(x) for x in ref[2:2 + nd])
        n = int(np.prod(dims))
        ids = [int(x) for x in ref[2 + nd:2 + nd + n]]
        objs = [object_dict(i, sub, depth) for i in ids]
        if n == 1:
            return objs[0]
        arr = np.empty(n, dtype=object)
        for i, o in enumerate(objs):
            arr[i] = o
        return arr.reshape(dims, order='F')
    if isinstance(v, np.ndarray) and v.dtype == object:
        out = np.empty(v.shape, dtype=object)
        for idx in np.ndindex(v.shape):
            out[idx] = resolve(v[idx], sub, depth)
        return out
    if isinstance(v, dict):
        return {k: resolve(x, sub, depth) for k, x in v.items()}
    return v


_cache = {}


def object_dict(oid, sub, depth):
    key = (id(sub), oid)
    if key in _cache:
        return _cache[key]
    cls_idx, _, _, t1, t2, dep = sub['objs'][oid]
    cls = sub['classes'][cls_idx]
    d = {'__class__': cls}
    _cache[key] = d
    # class defaults first, then saved properties
    dflt = sub['defaults'].ravel()
    if cls_idx < len(dflt) and isinstance(dflt[cls_idx], np.ndarray) and dflt[cls_idx].dtype == object \
            and dflt[cls_idx].size and isinstance(dflt[cls_idx].ravel()[0], dict):
        for k, x in dflt[cls_idx].ravel()[0].items():
            d[k] = resolve(x, sub, depth + 1)
    # each segment starts with an empty placeholder block, so ids index directly
    props = sub['t1'][t1] if t1 else sub['t2'][t2] if t2 else []
    for nidx, flag, val in props:
        pname = sub['name'](nidx)
        if flag == 0:
            d[pname] = sub['name'](val)
        elif flag == 1:
            d[pname] = resolve(sub['cells'][val + 2], sub, depth + 1)
        else:
            d[pname] = val
    return d
