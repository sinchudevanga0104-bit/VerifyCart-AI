export const MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB
export const MAX_VIDEO_SIZE_BYTES = 100 * 1024 * 1024; // 100 MB
export const MAX_PRODUCT_IMAGES = 8;

const IMAGE_MIME_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
]);

const ORDER_MIME_TYPES = new Set([
  ...IMAGE_MIME_TYPES,
  "application/pdf",
]);

const VIDEO_MIME_TYPES = new Set([
  "video/mp4",
  "video/quicktime",
  "video/webm",
]);

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / 1024 ** idx;
  return `${value.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function validateOrderFile(file) {
  if (!file) return "No file selected.";
  if (!ORDER_MIME_TYPES.has(file.type)) {
    return "Unsupported invoice format. Upload a PNG, JPG, WEBP, or PDF file.";
  }
  if (file.size > MAX_IMAGE_SIZE_BYTES) {
    return `File exceeds the ${formatBytes(MAX_IMAGE_SIZE_BYTES)} limit (${formatBytes(file.size)}).`;
  }
  return null;
}

export function validateProductImage(file) {
  if (!file) return "No image selected.";
  if (!IMAGE_MIME_TYPES.has(file.type)) {
    return `"${file.name}" must be PNG, JPG, or WEBP.`;
  }
  if (file.size > MAX_IMAGE_SIZE_BYTES) {
    return `"${file.name}" exceeds the ${formatBytes(MAX_IMAGE_SIZE_BYTES)} per-image limit.`;
  }
  return null;
}

export function validateUnboxingVideo(file) {
  if (!file) return "No video selected.";
  if (!VIDEO_MIME_TYPES.has(file.type)) {
    return "Unsupported video format. Upload MP4, MOV, or WEBM.";
  }
  if (file.size > MAX_VIDEO_SIZE_BYTES) {
    return `Video exceeds the ${formatBytes(MAX_VIDEO_SIZE_BYTES)} limit (${formatBytes(file.size)}).`;
  }
  return null;
}
