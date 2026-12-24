import Link from "next/link";
import ui from "./ui.module.css";

export function Screen({ title, note, children }) {
  return (
    <main className={ui.screen}>
      <div className={ui.title}>
        <h1>{title}</h1>
        {note ? <p>{note}</p> : null}
      </div>
      <div className={ui.cards}>{children}</div>
    </main>
  );
}

export function Card({ title, children }) {
  return (
    <section className={ui.card}>
      {title ? <h2>{title}</h2> : null}
      {children}
    </section>
  );
}

export function Row({ label, note, value, tone }) {
  return (
    <div className={ui.row}>
      <div>
        <span>{label}</span>
        {note ? <small>{note}</small> : null}
      </div>
      <strong className={tone ? ui[tone] : undefined}>{value}</strong>
    </div>
  );
}

export function LinkButton({ href, quiet, children }) {
  return <Link className={`${ui.button} ${quiet ? ui.quiet : ""}`} href={href}>{children}</Link>;
}
