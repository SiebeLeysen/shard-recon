"""Minimal MRtrix .mif reading and writing with numpy (single-file .mif only). Copy of microfit's scripts/mifio.py.

read_mif (path)                    -> numpy array, axes in image order, as float64
write_mif_like (template, data, path) writes data (X, Y, Z[, ...]) as Float32 with the voxel size and transform of
                                      template (read with mrinfo)
"""
import os, subprocess
import numpy as np

DTYPES = {'Float32LE': '<f4', 'Float64LE': '<f8', 'Float32BE': '>f4', 'Float64BE': '>f8', 'Float32': '<f4',
          'Float64': '<f8', 'UInt8': 'u1', 'Int8': 'i1', 'UInt16LE': '<u2', 'Int16LE': '<i2', 'UInt32LE': '<u4',
          'Int32LE': '<i4', 'UInt16BE': '>u2', 'Int16BE': '>i2', 'UInt32BE': '>u4', 'Int32BE': '>i4'}


def _header (path):
  with open (path, 'rb') as f:
    raw = f.read (1 << 16)
    while b'\nEND\n' not in raw:
      more = f.read (1 << 16)
      if not more: raise ValueError ('no END in .mif header: ' + path)
      raw += more
  keys = {}
  for line in raw[:raw.index (b'\nEND\n') + 5].decode ('latin-1').splitlines()[1:-1]:
    k, _, v = line.partition (':')
    keys.setdefault (k.strip(), []).append (v.strip())
  return keys


def mif_view (path):
  """Memory-mapped array view in image axis order (no data read until indexed)."""
  keys = _header (path)
  dims = [int (d) for d in keys['dim'][0].split (',')]
  layout = keys['layout'][0].split (',')
  fname, offset = keys['file'][0].split()
  if fname != '.':
    raise ValueError ('only single-file .mif supported')
  # layout: rank of each axis in memory order, with sign
  order = np.argsort ([int (l[1:]) for l in layout])
  data = np.memmap (path, dtype=DTYPES[keys['datatype'][0]], mode='r', offset=int (offset),
                    shape=tuple ([dims[a] for a in order][::-1]))
  arr = np.transpose (data.transpose (), np.argsort (order))         # memory order -> image axis order
  for a, l in enumerate (layout):
    if l[0] == '-':
      arr = np.flip (arr, a)
  return arr


def read_mif (path, dtype=float):
  """Whole image as a numpy array in image axis order (dtype=None keeps the stored type, e.g. float32)."""
  arr = mif_view (path)
  return np.array (arr, dtype=dtype if dtype is not None else arr.dtype)


def write_mif_like (template, data, path):
  tmp = path + '.npy.mif'
  shape = data.shape
  hdr = subprocess.run (['mrinfo', template, '-transform'], capture_output=True, text=True, check=True).stdout.split ('\n')
  vox = subprocess.run (['mrinfo', template, '-spacing'], capture_output=True, text=True, check=True).stdout.split ()[:3]
  head = 'mrtrix image\ndim: ' + ','.join (str (s) for s in shape) + '\n'
  head += 'vox: ' + ','.join (vox + ['1'] * (len (shape) - 3)) + '\n'
  head += 'layout: ' + ','.join ('+%d' % i for i in range (len (shape))) + '\ndatatype: Float32LE\n'
  for line in hdr[:3]:
    head += 'transform: ' + ','.join (line.split ()) + '\n'
  offset = len (head) + 40; offset += (-offset) % 16
  head += 'file: . %d\nEND\n' % offset
  with open (tmp, 'wb') as f:
    f.write (head.encode ('latin-1')); f.write (b'\0' * (offset - len (head)))
    f.write (np.asarray (data, dtype='<f4').ravel (order='F').tobytes ())
  os.replace (tmp, path)
