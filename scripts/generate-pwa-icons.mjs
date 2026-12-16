import { mkdir, writeFile } from 'node:fs/promises';
import { deflateSync } from 'node:zlib';

const output = new URL('../public/icons/', import.meta.url);
await mkdir(output, { recursive: true });

const crcTable = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  crcTable[n] = c >>> 0;
}
function crc32(buffer) {
  let c = 0xffffffff;
  for (const byte of buffer) c = crcTable[(c ^ byte) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const name = Buffer.from(type);
  const length = Buffer.alloc(4); length.writeUInt32BE(data.length);
  const checksum = Buffer.alloc(4); checksum.writeUInt32BE(crc32(Buffer.concat([name, data])));
  return Buffer.concat([length, name, data, checksum]);
}
function distanceToSegment(x, y, [ax, ay], [bx, by]) {
  const dx = bx - ax; const dy = by - ay;
  const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
  return Math.hypot(x - ax - t * dx, y - ay - t * dy);
}
function makePng(size) {
  const scale = size / 512;
  const path = [[78, 270], [169, 270], [226, 151], [313, 362], [367, 254], [441, 254]];
  const dark = [24, 56, 50]; const light = [217, 237, 200];
  const pixels = Buffer.alloc(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    let coverage = 0;
    for (const [ox, oy] of [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]) {
      const sx = (x + ox) / scale; const sy = (y + oy) / scale;
      let distance = Infinity;
      for (let i = 0; i < path.length - 1; i++) distance = Math.min(distance, distanceToSegment(sx, sy, path[i], path[i + 1]));
      if (Math.hypot(sx - 408, sy - 254) < 18 || distance < 13.5) coverage++;
    }
    const offset = (y * size + x) * 4;
    const alpha = coverage / 4;
    for (let channel = 0; channel < 3; channel++) pixels[offset + channel] = Math.round(dark[channel] * (1 - alpha) + light[channel] * alpha);
    pixels[offset + 3] = 255;
  }

  const scanlines = Buffer.alloc((size * 4 + 1) * size);
  for (let y = 0; y < size; y++) pixels.copy(scanlines, y * (size * 4 + 1) + 1, y * size * 4, (y + 1) * size * 4);
  const header = Buffer.alloc(13);
  header.writeUInt32BE(size, 0); header.writeUInt32BE(size, 4);
  header[8] = 8; header[9] = 6;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', header), chunk('IDAT', deflateSync(scanlines)), chunk('IEND', Buffer.alloc(0))
  ]);
}

for (const [size, name] of [[192, 'icon-192.png'], [512, 'icon-512.png'], [512, 'icon-512-maskable.png'], [180, 'apple-touch-icon.png']]) {
  await writeFile(new URL(name, output), makePng(size));
}
