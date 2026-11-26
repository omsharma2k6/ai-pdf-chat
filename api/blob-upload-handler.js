import { handleUpload } from '@vercel/blob/client';

/**
 * Official Vercel Serverless Function for Vercel Blob client uploads.
 * Route: /api/blob-upload-handler
 *
 * Implements the official @vercel/blob/client handleUpload protocol.
 * In a production Vercel deployment, the browser client calls upload() from
 * @vercel/blob/client, which executes its handshake against this endpoint.
 *
 * Security:
 * - Validates filename ends with .pdf
 * - Restricts content types strictly to application/pdf
 * - Enforces 50 MB maximum file size limit
 * - BLOB_READ_WRITE_TOKEN remains exclusively server-side
 */
export default async function handler(request, response) {
  if (request.method !== 'POST') {
    return response.status(405).json({ error: 'Method not allowed. Use POST.' });
  }

  let body = request.body;
  if (typeof body === 'string') {
    try {
      body = JSON.parse(body);
    } catch {
      return response.status(400).json({ error: 'Malformed JSON payload.' });
    }
  }

  try {
    const jsonResponse = await handleUpload({
      body,
      request,
      onBeforeGenerateToken: async (pathname, clientPayload) => {
        // 1. Validate PDF file presence and extension
        if (!pathname || typeof pathname !== 'string' || !pathname.toLowerCase().endsWith('.pdf')) {
          throw new Error('Invalid file type. Only PDF documents (.pdf) are allowed.');
        }

        // 2. Validate BLOB_READ_WRITE_TOKEN exists on server
        if (!process.env.BLOB_READ_WRITE_TOKEN) {
          throw new Error('BLOB_READ_WRITE_TOKEN is not configured on the server.');
        }

        return {
          allowedContentTypes: ['application/pdf'],
          maximumSizeInBytes: 50 * 1024 * 1024, // 50 MB
          tokenPayload: JSON.stringify({
            pathname,
            clientPayload: clientPayload || null,
          }),
        };
      },
      onUploadCompleted: async ({ blob, tokenPayload }) => {
        console.log(`Vercel Blob direct upload completed successfully: ${blob.url}`);
      },
    });

    return response.status(200).json(jsonResponse);
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : String(error);
    return response.status(400).json({ error: errorMessage });
  }
}
