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
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length);
  const checksum = Buffer.alloc(4);
  checksum.writeUInt32BE(crc32(Buffer.concat([name, data])));
  return Buffer.concat([length, name, data, checksum]);
}

function flattenCubic(p0, p1, p2, p3, steps = 24) {
  const pts = [];
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const mt = 1 - t;
    pts.push([
      mt * mt * mt * p0[0] + 3 * mt * mt * t * p1[0] + 3 * mt * t * t * p2[0] + t * t * t * p3[0],
      mt * mt * mt * p0[1] + 3 * mt * mt * t * p1[1] + 3 * mt * t * t * p2[1] + t * t * t * p3[1]
    ]);
  }
  return pts;
}

const rawPolygons = [
  // Left arm + upper torso crescent
  [
    [116, 134],
    ...flattenCubic([116, 134], [122, 162], [166, 184], [214, 198]),
    ...flattenCubic([214, 198], [252, 210], [260, 250], [220, 294]),
    ...flattenCubic([220, 294], [240, 254], [232, 232], [184, 212]),
    ...flattenCubic([184, 212], [136, 192], [112, 164], [112, 140]),
    ...flattenCubic([112, 140], [112, 135], [115, 132], [116, 134])
  ],
  // Right raised arm (cleanly separated from lower ribbons)
  [
    [356, 84],
    ...flattenCubic([356, 84], [364, 120], [344, 172], [290, 218]),
    ...flattenCubic([290, 218], [278, 196], [290, 170], [314, 146]),
    ...flattenCubic([314, 146], [334, 126], [348, 106], [354, 84])
  ],
  // Upper flowing motion ribbon
  [
    [276, 234],
    ...flattenCubic([276, 234], [284, 276], [258, 310], [210, 340]),
    ...flattenCubic([210, 340], [174, 364], [156, 388], [146, 414]),
    ...flattenCubic([146, 414], [142, 380], [158, 338], [204, 306]),
    ...flattenCubic([204, 306], [242, 278], [266, 256], [276, 234])
  ],
  // Lower parallel motion ribbon
  [
    [294, 288],
    ...flattenCubic([294, 288], [298, 326], [270, 356], [228, 384]),
    ...flattenCubic([228, 384], [198, 404], [182, 424], [174, 446]),
    ...flattenCubic([174, 446], [172, 414], [188, 382], [228, 354]),
    ...flattenCubic([228, 354], [264, 328], [284, 310], [294, 288])
  ]
];

const polygons = rawPolygons.map((pts) => {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of pts) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  return { pts, minX, minY, maxX, maxY };
});

function pointInPoly(x, y, { pts, minX, minY, maxX, maxY }) {
  if (x < minX || x > maxX || y < minY || y > maxY) return false;
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i];
    const [xj, yj] = pts[j];
    const intersect = (yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function insideFigure(sx, sy) {
  const dx = sx - 236;
  const dy = sy - 144;
  if (dx * dx + dy * dy <= 32 * 32) return true;
  for (const poly of polygons) {
    if (pointInPoly(sx, sy, poly)) return true;
  }
  return false;
}

function makePng(size, maskable = false) {
  const scale = size / 512;
  const bgStart = [33, 88, 71];   // #215847
  const bgEnd = [54, 121, 101];   // #367965
  const fg = [215, 235, 145];     // #d7eb91
  const pixels = Buffer.alloc(size * size * 4);
  const paddingScale = maskable ? 0.84 : 1.0;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let coverage = 0;
      for (const oy of [0.17, 0.5, 0.83]) {
        for (const ox of [0.17, 0.5, 0.83]) {
          const sx = ((x + ox) / scale - 256) / paddingScale + 256;
          const sy = ((y + oy) / scale - 256) / paddingScale + 256;
          if (insideFigure(sx, sy)) coverage++;
        }
      }
      const alpha = coverage / 9;
      const g = Math.max(0, Math.min(1, (x / size + (1 - y / size)) * 0.5));
      const offset = (y * size + x) * 4;
      for (let c = 0; c < 3; c++) {
        const bg = bgStart[c] * (1 - g) + bgEnd[c] * g;
        pixels[offset + c] = Math.round(bg * (1 - alpha) + fg[c] * alpha);
      }
      pixels[offset + 3] = 255;
    }
  }

  const scanlines = Buffer.alloc((size * 4 + 1) * size);
  for (let y = 0; y < size; y++) {
    pixels.copy(scanlines, y * (size * 4 + 1) + 1, y * size * 4, (y + 1) * size * 4);
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(size, 0);
  header.writeUInt32BE(size, 4);
  header[8] = 8;
  header[9] = 6;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(scanlines)),
    chunk('IEND', Buffer.alloc(0))
  ]);
}

for (const [size, name, maskable] of [
  [192, 'icon-192.png', false],
  [512, 'icon-512.png', false],
  [512, 'icon-512-maskable.png', true],
  [180, 'apple-touch-icon.png', false]
]) {
  await writeFile(new URL(name, output), makePng(size, maskable));
}
console.log('Generated Option 2 PWA icons.');
