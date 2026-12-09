import fs from 'node:fs';
import zlib from 'node:zlib';

export interface NpyTensor {
  dtype: string;
  shape: number[];
  data: Float32Array | Float64Array | Int32Array | BigInt64Array | string[];
}

/**
 * Pure Node.js NumPy .npy v1/v2 binary parser.
 * Supports <f4, <f8, <i4, <i8, and Unicode/ASCII string scalars (<U*, |S*).
 */
export function parseNpy(buf: Buffer): NpyTensor {
  // Check magic "\x93NUMPY"
  if (
    buf.length < 10 ||
    buf[0] !== 0x93 ||
    buf.subarray(1, 6).toString('ascii') !== 'NUMPY'
  ) {
    throw new Error('Invalid .npy header magic');
  }

  const major = buf[6];
  const headerLen = major >= 2 ? buf.readUInt32LE(8) : buf.readUInt16LE(8);
  const dataOffset = (major >= 2 ? 12 : 10) + headerLen;
  const headerStr = buf.subarray(major >= 2 ? 12 : 10, dataOffset).toString('latin1');

  const descrMatch = headerStr.match(/'descr'\s*:\s*'([^']+)'/);
  const shapeMatch = headerStr.match(/'shape'\s*:\s*\(([^)]*)\)/);
  if (!descrMatch || !shapeMatch) {
    throw new Error(`Malformed .npy header: ${headerStr}`);
  }

  const dtype = descrMatch[1];
  const shape = shapeMatch[1]
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => Number(s));

  const count = shape.length === 0 ? 1 : shape.reduce((a, b) => a * b, 1);
  const raw = buf.subarray(dataOffset);

  // Copy into aligned ArrayBuffer so TypedArray views never throw alignment errors
  const aligned = new ArrayBuffer(raw.byteLength);
  new Uint8Array(aligned).set(raw);

  if (dtype === '<f4' || dtype === '|f4') {
    return { dtype, shape, data: new Float32Array(aligned, 0, count) };
  }
  if (dtype === '<f8' || dtype === '|f8') {
    return { dtype, shape, data: new Float64Array(aligned, 0, count) };
  }
  if (dtype === '<i4') {
    return { dtype, shape, data: new Int32Array(aligned, 0, count) };
  }
  if (dtype === '<i8') {
    return { dtype, shape, data: new BigInt64Array(aligned, 0, count) };
  }
  if (dtype.startsWith('<U')) {
    const charCount = Number(dtype.slice(2));
    const stride = charCount * 4;
    const strings: string[] = [];
    for (let i = 0; i < count; i++) {
      let s = '';
      for (let c = 0; c < charCount; c++) {
        const code = raw.readUInt32LE(i * stride + c * 4);
        if (code !== 0) s += String.fromCodePoint(code);
      }
      strings.push(s);
    }
    return { dtype, shape, data: strings };
  }
  if (dtype.startsWith('|S')) {
    const byteCount = Number(dtype.slice(2));
    const strings: string[] = [];
    for (let i = 0; i < count; i++) {
      const slice = raw.subarray(i * byteCount, (i + 1) * byteCount);
      strings.push(slice.toString('utf8').replace(/\0+$/, ''));
    }
    return { dtype, shape, data: strings };
  }

  // Fallback float32
  return { dtype, shape, data: new Float32Array(aligned) };
}

/**
 * Pure Node.js .npz (ZIP archive of .npy files) reader using built-in node:zlib.
 * Parses the ZIP Central Directory (reliable even when local headers use data descriptors).
 */
export function loadNpzFile(filePath: string): Record<string, NpyTensor> {
  const buf = fs.readFileSync(filePath);
  const result: Record<string, NpyTensor> = {};

  // Locate End of Central Directory (EOCD) signature 0x06054b50
  let eocdOffset = -1;
  for (let i = buf.length - 22; i >= Math.max(0, buf.length - 65558); i--) {
    if (buf.readUInt32LE(i) === 0x06054b50) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset === -1) {
    throw new Error(`Not a valid ZIP/.npz archive: ${filePath}`);
  }

  const totalEntries = buf.readUInt16LE(eocdOffset + 10);
  let cdOffset = buf.readUInt32LE(eocdOffset + 16);

  for (let idx = 0; idx < totalEntries; idx++) {
    if (buf.readUInt32LE(cdOffset) !== 0x02014b50) {
      throw new Error(`Invalid ZIP central directory entry at ${cdOffset}`);
    }

    const compressionMethod = buf.readUInt16LE(cdOffset + 10);
    const compressedSize = buf.readUInt32LE(cdOffset + 20);
    const nameLen = buf.readUInt16LE(cdOffset + 28);
    const extraLen = buf.readUInt16LE(cdOffset + 30);
    const commentLen = buf.readUInt16LE(cdOffset + 32);
    const localHeaderOffset = buf.readUInt32LE(cdOffset + 42);

    const fileName = buf.subarray(cdOffset + 46, cdOffset + 46 + nameLen).toString('utf8');
    cdOffset += 46 + nameLen + extraLen + commentLen;

    if (!fileName.endsWith('.npy')) continue;

    // Read local file header to compute exact compressed payload offset
    const localNameLen = buf.readUInt16LE(localHeaderOffset + 26);
    const localExtraLen = buf.readUInt16LE(localHeaderOffset + 28);
    const payloadStart = localHeaderOffset + 30 + localNameLen + localExtraLen;
    const compressedPayload = buf.subarray(payloadStart, payloadStart + compressedSize);

    let npyBuffer: Buffer;
    if (compressionMethod === 0) {
      npyBuffer = compressedPayload;
    } else if (compressionMethod === 8) {
      npyBuffer = zlib.inflateRawSync(compressedPayload);
    } else {
      throw new Error(`Unsupported ZIP compression method ${compressionMethod} for ${fileName}`);
    }

    const key = fileName.slice(0, -4);
    result[key] = parseNpy(npyBuffer);
  }

  return result;
}
