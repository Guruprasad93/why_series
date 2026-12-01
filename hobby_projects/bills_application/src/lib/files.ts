/**
 * Upload validation and page conversion.
 *
 * The media type is sniffed from the bytes, not taken from the browser's
 * `Content-Type` or the filename extension: both are attacker-controlled and
 * both are routinely wrong even without an attacker (iOS reports HEIC files as
 * `image/jpeg` in some flows).
 */

export const ALLOWED_UPLOAD_TYPES = [
  "image/jpeg",
  "image/png",
  "image/webp",
  "image/heic",
  "image/heif",
  "application/pdf",
] as const;

export type AllowedUploadType = (typeof ALLOWED_UPLOAD_TYPES)[number];

/** Per-file cap. Phone photos run 2–6 MB; 20 MB is generous without being silly. */
export const MAX_FILE_BYTES = 20 * 1024 * 1024;
/** Per-receipt cap, i.e. pages belonging to one logical receipt. */
export const MAX_PAGES_PER_RECEIPT = 20;

const EXTENSIONS: Record<AllowedUploadType, string> = {
  "image/jpeg": "jpg",
  "image/png": "png",
  "image/webp": "webp",
  "image/heic": "heic",
  "image/heif": "heif",
  "application/pdf": "pdf",
};

export function extensionFor(mimeType: string): string {
  return EXTENSIONS[mimeType as AllowedUploadType] ?? "bin";
}

function startsWith(bytes: Uint8Array, signature: number[], offset = 0): boolean {
  if (bytes.length < offset + signature.length) return false;
  return signature.every((byte, i) => bytes[offset + i] === byte);
}

function asciiAt(bytes: Uint8Array, offset: number, length: number): string {
  if (bytes.length < offset + length) return "";
  return String.fromCharCode(...bytes.subarray(offset, offset + length));
}

/**
 * Identifies the media type from the file's own bytes.
 * Returns null for anything not in the allow-list.
 */
export function sniffMimeType(bytes: Uint8Array): AllowedUploadType | null {
  if (startsWith(bytes, [0xff, 0xd8, 0xff])) return "image/jpeg";
  if (startsWith(bytes, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) return "image/png";
  if (startsWith(bytes, [0x25, 0x50, 0x44, 0x46])) return "application/pdf"; // %PDF
  if (asciiAt(bytes, 0, 4) === "RIFF" && asciiAt(bytes, 8, 4) === "WEBP") return "image/webp";
  // ISO base media file format: ....ftyp<brand>
  if (asciiAt(bytes, 4, 4) === "ftyp") {
    const brand = asciiAt(bytes, 8, 4).toLowerCase();
    if (["heic", "heix", "hevc", "hevx", "heim", "heis"].includes(brand)) return "image/heic";
    if (["mif1", "msf1", "heif"].includes(brand)) return "image/heif";
  }
  return null;
}

export type UploadRejection = { filename: string; reason: string };

export type ValidatedUpload = {
  filename: string;
  mimeType: AllowedUploadType;
  bytes: Uint8Array;
};

/** Validates one uploaded file: size, then sniffed type. */
export function validateUpload(
  filename: string,
  bytes: Uint8Array,
): { ok: true; file: ValidatedUpload } | { ok: false; rejection: UploadRejection } {
  if (bytes.byteLength === 0) {
    return { ok: false, rejection: { filename, reason: "the file is empty" } };
  }
  if (bytes.byteLength > MAX_FILE_BYTES) {
    const mb = (bytes.byteLength / (1024 * 1024)).toFixed(1);
    return {
      ok: false,
      rejection: { filename, reason: `${mb} MB exceeds the ${MAX_FILE_BYTES / 1024 / 1024} MB limit` },
    };
  }
  const mimeType = sniffMimeType(bytes);
  if (!mimeType) {
    return {
      ok: false,
      rejection: {
        filename,
        reason: "not a JPEG, PNG, WebP, HEIC or PDF (the file's contents were checked, not its name)",
      },
    };
  }
  return { ok: true, file: { filename, mimeType, bytes } };
}

/**
 * Converts pages a provider cannot read into ones it can.
 *
 * Gemini accepts HEIC/HEIF directly, so this is a no-op on the default path.
 * Claude does not, so HEIC is transcoded to JPEG — and the original upload is
 * never touched: conversion happens on bytes in memory, on the way to the
 * model (spec §5).
 */
export async function convertPageForProvider(
  page: { mimeType: string; bytes: Uint8Array },
  supportedMimeTypes: ReadonlySet<string>,
): Promise<{ mimeType: string; bytes: Uint8Array; converted: boolean }> {
  if (supportedMimeTypes.has(page.mimeType)) {
    return { ...page, converted: false };
  }

  if (page.mimeType === "image/heic" || page.mimeType === "image/heif") {
    if (!supportedMimeTypes.has("image/jpeg")) {
      throw new Error(`Provider accepts neither ${page.mimeType} nor image/jpeg`);
    }
    const { default: heicConvert } = await import("heic-convert");
    const jpeg = await heicConvert({
      buffer: Buffer.from(page.bytes) as unknown as ArrayBufferLike as never,
      format: "JPEG",
      quality: 0.92,
    });
    return { mimeType: "image/jpeg", bytes: new Uint8Array(jpeg), converted: true };
  }

  throw new Error(`No conversion available from ${page.mimeType} for this provider`);
}
