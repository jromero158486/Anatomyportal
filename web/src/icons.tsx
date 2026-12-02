import type { ReactNode } from "react";

const svg = (body: ReactNode, fill = false) => (
  <svg
    className="icon"
    viewBox="0 0 24 24"
    width="1.1em"
    height="1.1em"
    fill={fill ? "currentColor" : "none"}
    stroke="currentColor"
    strokeWidth={2}
    strokeLinecap="round"
    strokeLinejoin="round"
    aria-hidden="true"
  >
    {body}
  </svg>
);

export const Icon = {
  brush: svg(
    <>
      <path d="M4 20l4-1 11-11-3-3L5 16z" />
      <path d="M14 7l3 3" />
    </>,
  ),
  grow: svg(<path d="M12 2l2.2 7.8L22 12l-7.8 2.2L12 22l-2.2-7.8L2 12l7.8-2.2z" />, true),
  erase: svg(
    <>
      <path d="M8 20h12" />
      <path d="M4 15l9-9 6 6-7 7H8z" />
      <path d="M9 10l6 6" />
    </>,
  ),
  interpolate: svg(
    <>
      <path d="M8 20V4M4 8l4-4 4 4" />
      <path d="M16 4v16M12 16l4 4 4-4" />
    </>,
  ),
  undo: svg(
    <>
      <path d="M4 10h11a5 5 0 010 10h-4" />
      <path d="M8 6l-4 4 4 4" />
    </>,
  ),
  clear: svg(<path d="M6 6l12 12M18 6L6 18" />),
  save: svg(
    <>
      <path d="M12 4v11M7 10l5 5 5-5" />
      <path d="M5 20h14" />
    </>,
  ),
  check: svg(<path d="M5 12l5 5 9-10" />),
  open: svg(<path d="M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2z" />),
  halfCircle: svg(
    <>
      <circle cx="12" cy="12" r="8" />
      <path d="M12 4a8 8 0 000 16z" fill="currentColor" />
    </>,
  ),
  diamond: svg(<path d="M12 3l8 9-8 9-8-9z" />, true),
  dottedCircle: svg(<circle cx="12" cy="12" r="8" strokeDasharray="2.5 3" />),
  target: svg(
    <>
      <circle cx="12" cy="12" r="8" />
      <circle cx="12" cy="12" r="3" />
    </>,
  ),
  errors: svg(<path d="M12 4v8M8 8h8M8 19h8" />),
  sigma: svg(<path d="M18 5H6l6 7-6 7h12" />),
  snowflake: svg(
    <>
      <path d="M12 2v20M3.3 7l17.4 10M3.3 17L20.7 7" />
      <path d="M9 4l3 2 3-2M9 20l3-2 3 2" />
    </>,
  ),
  prev: svg(<path d="M15 5l-7 7 7 7" />),
  next: svg(<path d="M9 5l7 7-7 7" />),
  volume: svg(
    <>
      <circle cx="12" cy="12" r="8" />
      <path d="M9 5v14M12 4v16M15 5v14" />
    </>,
  ),
  warn: svg(
    <>
      <path d="M12 3l10 18H2z" />
      <path d="M12 10v5M12 18v.5" />
    </>,
  ),
};
