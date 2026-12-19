// Count tokens with cl100k_base and o200k_base for chosen string fields of a JSONL file.
// Usage (from this folder, after `npm install`): node tok.mjs <in.jsonl> <out.jsonl> <field,field,...>
// Each output line holds the record's id, condition and stage, plus <field>_cl100k and <field>_o200k.
// js-tiktoken bundles the rank files, so no network download is needed (tiktoken in Python fetches them).
import fs from 'node:fs';
import readline from 'node:readline';
import { Tiktoken } from 'js-tiktoken/lite';
import cl100k from 'js-tiktoken/ranks/cl100k_base';
import o200k from 'js-tiktoken/ranks/o200k_base';

const [, , inp, outp, fieldsArg] = process.argv;
if (!inp || !outp || !fieldsArg) {
  console.error('usage: node tok.mjs <in.jsonl> <out.jsonl> <field,field,...>');
  process.exit(1);
}
const fields = fieldsArg.split(',');
const enc = { cl100k: new Tiktoken(cl100k), o200k: new Tiktoken(o200k) };
const out = fs.createWriteStream(outp);
const rl = readline.createInterface({ input: fs.createReadStream(inp), crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  const r = JSON.parse(line);
  const o = { id: r.item_id ?? r.id, cond: r.condition_key ?? null, stage: r.stage ?? null };
  for (const f of fields) {
    const v = r[f];
    o[`${f}_cl100k`] = typeof v === 'string' ? enc.cl100k.encode(v).length : null;
    o[`${f}_o200k`] = typeof v === 'string' ? enc.o200k.encode(v).length : null;
  }
  out.write(JSON.stringify(o) + '\n');
}
out.end();
