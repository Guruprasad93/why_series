import { describe, expect, it } from "vitest";

import {
  MAX_FILE_BYTES,
  convertPageForProvider,
  extensionFor,
  sniffMimeType,
  validateUpload,
} from "@/lib/files";

function bytes(...values: number[]): Uint8Array {
  return new Uint8Array(values);
}

function withAscii(prefix: number[], text: string, pad = 0): Uint8Array {
  const ascii = [...text].map((char) => char.charCodeAt(0));
  return new Uint8Array([...prefix, ...ascii, ...new Array(pad).fill(0)]);
}

describe("sniffMimeType", () => {
  it("identifies the formats we accept from their magic bytes", () => {
    expect(sniffMimeType(bytes(0xff, 0xd8, 0xff, 0xe0, 0, 0))).toBe("image/jpeg");
    expect(sniffMimeType(bytes(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a))).toBe("image/png");
    expect(sniffMimeType(withAscii([], "%PDF-1.7"))).toBe("application/pdf");
    expect(sniffMimeType(withAscii([], "RIFF\u0000\u0000\u0000\u0000WEBPVP8 "))).toBe("image/webp");
    expect(sniffMimeType(withAscii([0, 0, 0, 0x18], "ftypheic", 8))).toBe("image/heic");
    expect(sniffMimeType(withAscii([0, 0, 0, 0x18], "ftypmif1", 8))).toBe("image/heif");
  });

  it("does not trust a filename or a declared type — only the bytes", () => {
    // A text file named receipt.jpg must not pass as an image.
    expect(sniffMimeType(withAscii([], "This is just text, not an image"))).toBeNull();
    expect(sniffMimeType(bytes(0x00, 0x01, 0x02, 0x03))).toBeNull();
    expect(sniffMimeType(new Uint8Array(0))).toBeNull();
  });
});

describe("validateUpload", () => {
  const jpeg = bytes(0xff, 0xd8, 0xff, 0xe0, 1, 2, 3);

  it("accepts a real image", () => {
    const result = validateUpload("receipt.jpg", jpeg);
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.file.mimeType).toBe("image/jpeg");
  });

  it("rejects an empty file", () => {
    const result = validateUpload("empty.jpg", new Uint8Array(0));
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.rejection.reason).toMatch(/empty/);
  });

  it("rejects a file over the size limit", () => {
    const tooBig = new Uint8Array(MAX_FILE_BYTES + 1);
    tooBig.set(jpeg, 0);
    const result = validateUpload("huge.jpg", tooBig);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.rejection.reason).toMatch(/exceeds/);
  });

  it("rejects a disguised file and says the contents were checked", () => {
    const result = validateUpload("receipt.jpg", withAscii([], "<html>nope</html>"));
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.rejection.reason).toMatch(/contents were checked/);
  });
});

describe("extensionFor", () => {
  it("maps accepted types to extensions and anything else to .bin", () => {
    expect(extensionFor("image/jpeg")).toBe("jpg");
    expect(extensionFor("application/pdf")).toBe("pdf");
    expect(extensionFor("image/heic")).toBe("heic");
    expect(extensionFor("application/zip")).toBe("bin");
  });
});

describe("convertPageForProvider", () => {
  const geminiTypes = new Set(["image/jpeg", "image/png", "image/heic", "application/pdf"]);
  const anthropicTypes = new Set(["image/jpeg", "image/png", "application/pdf"]);

  it("leaves a page alone when the provider already accepts it", async () => {
    const page = { mimeType: "image/heic", bytes: bytes(1, 2, 3) };
    const result = await convertPageForProvider(page, geminiTypes);
    expect(result.converted).toBe(false);
    expect(result.mimeType).toBe("image/heic");
    expect(result.bytes).toBe(page.bytes);
  });

  it("refuses rather than guessing when no conversion exists", async () => {
    await expect(
      convertPageForProvider({ mimeType: "image/tiff", bytes: bytes(1) }, anthropicTypes),
    ).rejects.toThrow(/No conversion available/);
  });

  it("attempts HEIC to JPEG for a provider that cannot read HEIC", async () => {
    // Not a real HEIC payload, so the decoder must fail — the point is that the
    // conversion path is selected rather than the page being passed through.
    await expect(
      convertPageForProvider({ mimeType: "image/heic", bytes: bytes(1, 2, 3) }, anthropicTypes),
    ).rejects.toThrow();
  });
});
