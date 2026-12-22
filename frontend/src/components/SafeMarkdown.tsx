import type { ReactNode } from "react";

const INLINE_TOKEN_RE =
  /(`[^`\n]+`|\*\*([^*\n]+?)\*\*|__([^_\n]+?)__|\*(?!\s)([^*\n]+?)(?<!\s)\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\))/g;

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  let lastIndex = 0;
  let tokenIdx = 0;

  for (const match of text.matchAll(INLINE_TOKEN_RE)) {
    const start = match.index ?? 0;
    if (start > lastIndex) {
      nodes.push(text.slice(lastIndex, start));
    }

    const full = match[0];
    const boldStar = match[2];
    const boldUnder = match[3];
    const italicStar = match[4];
    const linkLabel = match[5];
    const linkHref = match[6];
    const key = `${keyPrefix}-${tokenIdx++}`;

    if (full.startsWith("`") && full.endsWith("`")) {
      nodes.push(
        <code
          key={key}
          className="ltr-box inline-block rounded-md border border-[#2A2A32] bg-[#1D1D22] px-1.5 py-0.5 font-mono text-[13px] text-[#FACC15]"
        >
          {full.slice(1, -1)}
        </code>,
      );
    } else if (boldStar !== undefined || boldUnder !== undefined) {
      nodes.push(
        <strong key={key} className="font-extrabold text-[#FEF08A]">
          {boldStar ?? boldUnder}
        </strong>,
      );
    } else if (italicStar !== undefined) {
      nodes.push(
        <em key={key} className="italic text-[#FFFFFF]">
          {italicStar}
        </em>,
      );
    } else if (linkLabel !== undefined && linkHref !== undefined) {
      nodes.push(
        <a
          key={key}
          href={linkHref}
          target="_blank"
          rel="noopener noreferrer"
          className="font-semibold text-[#FACC15] underline decoration-[#FACC15]/50 underline-offset-4 transition hover:text-[#FEF08A]"
        >
          {linkLabel}
        </a>,
      );
    } else {
      nodes.push(full);
    }

    lastIndex = start + full.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

const HEADING_RE = /^(#{1,4})\s+(.*)$/;
const UNORDERED_RE = /^\s*[-*•]\s+(.*)$/;
const ORDERED_RE = /^\s*[0-9۰-۹]+[.)]\s+(.*)$/;

export function SafeMarkdown({ content }: { content: string }) {
  const lines = content.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;
  let blockKey = 0;

  while (i < lines.length) {
    const raw = lines[i];
    if (!raw.trim()) {
      i += 1;
      continue;
    }

    const headingMatch = raw.match(HEADING_RE);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2].trim();
      const cls =
        level <= 2
          ? "mt-2 text-base font-extrabold text-[#FFFFFF]"
          : "mt-1.5 text-[15px] font-extrabold text-[#FFFFFF]";
      blocks.push(
        <h4 key={`b-${blockKey++}`} className={cls}>
          {renderInline(text, `h-${blockKey}`)}
        </h4>,
      );
      i += 1;
      continue;
    }

    if (UNORDERED_RE.test(raw)) {
      const items: string[] = [];
      while (i < lines.length) {
        const m = lines[i].match(UNORDERED_RE);
        if (!m) break;
        items.push(m[1].trim());
        i += 1;
      }
      const listId = blockKey++;
      blocks.push(
        <ul
          key={`b-${listId}`}
          className="list-disc space-y-2 pr-5 text-[15px] leading-8 text-[#F4F4F5] marker:text-[#FACC15]"
        >
          {items.map((item, idx) => (
            <li key={`li-${listId}-${idx}`}>{renderInline(item, `ul-${listId}-${idx}`)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    if (ORDERED_RE.test(raw)) {
      const items: string[] = [];
      while (i < lines.length) {
        const m = lines[i].match(ORDERED_RE);
        if (!m) break;
        items.push(m[1].trim());
        i += 1;
      }
      const listId = blockKey++;
      blocks.push(
        <ol
          key={`b-${listId}`}
          className="list-decimal space-y-2 pr-5 text-[15px] leading-8 text-[#F4F4F5] marker:font-bold marker:text-[#FACC15]"
        >
          {items.map((item, idx) => (
            <li key={`oli-${listId}-${idx}`}>{renderInline(item, `ol-${listId}-${idx}`)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !HEADING_RE.test(lines[i]) &&
      !UNORDERED_RE.test(lines[i]) &&
      !ORDERED_RE.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    const paraId = blockKey++;
    blocks.push(
      <p key={`b-${paraId}`} className="text-[15px] leading-8 text-[#F4F4F5]">
        {paraLines.map((line, idx) => (
          <span key={`p-${paraId}-${idx}`}>
            {idx > 0 && <br />}
            {renderInline(line, `p-${paraId}-${idx}`)}
          </span>
        ))}
      </p>,
    );
  }

  return <div className="space-y-3">{blocks}</div>;
}
