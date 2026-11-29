import { createClient, type SupabaseClient } from "@supabase/supabase-js";

import { storageEnv } from "@/env";

/**
 * Receipt file storage (Supabase Storage, private bucket).
 *
 * Objects are never public: the browser only ever sees short-lived signed URLs
 * minted server-side after an ownership check (spec §17). There is no
 * browser-side Supabase client, so only the secret key is ever used and it
 * never leaves the server.
 *
 * Key layout: {userId}/{receiptId}/{pageIndex}-{sha256}.{ext}
 * The userId prefix is what makes ownership checkable from the key alone.
 */

const SIGNED_URL_TTL_SECONDS = 300;

let client: SupabaseClient | null = null;

function supabase(): SupabaseClient {
  const env = storageEnv();
  client ??= createClient(env.SUPABASE_URL, env.SUPABASE_SECRET_KEY, {
    auth: { persistSession: false, autoRefreshToken: false },
  });
  return client;
}

function bucketName(): string {
  return storageEnv().SUPABASE_STORAGE_BUCKET;
}

function bucket() {
  return supabase().storage.from(bucketName());
}

export class StorageError extends Error {}

export function buildStorageKey(params: {
  userId: string;
  receiptId: string;
  pageIndex: number;
  sha256: string;
  extension: string;
}): string {
  const ext = params.extension.replace(/^\./, "").toLowerCase();
  return `${params.userId}/${params.receiptId}/${params.pageIndex}-${params.sha256.slice(0, 16)}.${ext}`;
}

/** True when the key belongs to this user. Checked before any signed URL. */
export function keyBelongsToUser(key: string, userId: string): boolean {
  return key.startsWith(`${userId}/`);
}

export async function uploadObject(params: {
  key: string;
  body: Uint8Array | ArrayBuffer | Blob;
  contentType: string;
  upsert?: boolean;
}): Promise<void> {
  const { error } = await bucket().upload(params.key, params.body, {
    contentType: params.contentType,
    upsert: params.upsert ?? false,
  });
  if (error) throw new StorageError(`Upload failed for ${params.key}: ${error.message}`);
}

/**
 * Mints a short-lived signed URL. Throws if the key is not owned by the user —
 * callers must pass the authenticated user, never a user id from the request
 * body.
 */
export async function createSignedUrl(
  key: string,
  userId: string,
  expiresIn: number = SIGNED_URL_TTL_SECONDS,
): Promise<string> {
  if (!keyBelongsToUser(key, userId)) {
    throw new StorageError("Refusing to sign an object that belongs to another user");
  }
  const { data, error } = await bucket().createSignedUrl(key, expiresIn);
  if (error || !data?.signedUrl) {
    throw new StorageError(`Could not sign ${key}: ${error?.message ?? "no URL returned"}`);
  }
  return data.signedUrl;
}

/**
 * Mints a signed URL the browser can upload one object to, directly.
 *
 * Receipt photos run to tens of megabytes, and routing them through a
 * serverless function would hit its request-body limit. Uploading straight to
 * storage avoids that, and the secret key still never leaves the server — the
 * browser only ever gets a single-object, short-lived token.
 *
 * Because the bytes do not pass through us, they are unverified until
 * `/process` downloads them and sniffs the real media type.
 */
export async function createSignedUploadUrl(
  key: string,
  userId: string,
): Promise<{ signedUrl: string; token: string }> {
  if (!keyBelongsToUser(key, userId)) {
    throw new StorageError("Refusing to issue an upload URL outside the user's own prefix");
  }
  const { data, error } = await bucket().createSignedUploadUrl(key);
  if (error || !data?.signedUrl) {
    throw new StorageError(
      `Could not create an upload URL for ${key}: ${error?.message ?? "no URL returned"}`,
    );
  }
  return { signedUrl: data.signedUrl, token: data.token };
}

export async function downloadObject(key: string): Promise<Uint8Array> {
  const { data, error } = await bucket().download(key);
  if (error || !data) {
    throw new StorageError(`Download failed for ${key}: ${error?.message ?? "no data"}`);
  }
  return new Uint8Array(await data.arrayBuffer());
}

export async function removeObject(key: string): Promise<void> {
  const { error } = await bucket().remove([key]);
  if (error) throw new StorageError(`Delete failed for ${key}: ${error.message}`);
}

/** Public URL of an object — only used to prove the bucket is NOT public. */
export function publicUrlForTesting(key: string): string {
  const env = storageEnv();
  return `${env.SUPABASE_URL}/storage/v1/object/public/${env.SUPABASE_STORAGE_BUCKET}/${key}`;
}

/** Creates the private bucket if it does not exist. Used by `npm run storage:setup`. */
export async function ensureBucket(): Promise<{ created: boolean; name: string }> {
  const name = bucketName();
  const { data: existing } = await supabase().storage.getBucket(name);
  if (existing) return { created: false, name };
  const { error } = await supabase().storage.createBucket(name, { public: false });
  if (error) throw new StorageError(`Could not create bucket ${name}: ${error.message}`);
  return { created: true, name };
}
