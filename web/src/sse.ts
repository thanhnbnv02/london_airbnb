export interface ServerEvent {
  name: string;
  data: string;
}

/**
 * Read server-sent events from a response body. Browsers' EventSource only does GET, and
 * `/predict` is a POST. An event can arrive in pieces, and the API sends `: ping` comments
 * while it waits. An event cut off by the end of the stream is dropped, as the standard says.
 */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<ServerEvent> {
  const reader = body.pipeThrough(new TextDecoderStream() as TransformStream<Uint8Array, string>).getReader();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      // A trailing \r may be half of a \r\n, so it waits for the next piece.
      buffer = (buffer + value).replace(/\r\n|\r(?!$)/g, "\n");
      let end: number;
      while ((end = buffer.indexOf("\n\n")) !== -1) {
        const event = parseEvent(buffer.slice(0, end));
        buffer = buffer.slice(end + 2);
        if (event) yield event;
      }
    }
  } finally {
    // The reader may stop early, once it has what it needs.
    await reader.cancel().catch(() => {});
  }
}

function parseEvent(block: string): ServerEvent | null {
  let name = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    const match = /^(event|data): ?(.*)$/.exec(line);
    if (match?.[1] === "event") name = match[2];
    else if (match?.[1] === "data") data.push(match[2]);
  }
  return data.length > 0 ? { name, data: data.join("\n") } : null;
}
