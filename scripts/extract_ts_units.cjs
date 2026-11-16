/**
 * Syntax-aware JS/TS unit extraction for corpus v3.
 *
 * Uses the TypeScript compiler API that is already installed for the Studio
 * frontend. Emits one complete AST node (function, class, method, arrow
 * function, constructor, accessor) per JSONL record, preserving the exact
 * source slice including indentation, decorators and JSDoc.
 *
 * This script only parses local, owner-approved repository clones. It never
 * executes repository code.
 */

const fs = require("fs");
const path = require("path");
const readline = require("readline");

const TS_PATH = process.argv[2];
const MANIFEST = process.argv[3];
const OUT = process.argv[4];
const ts = require(path.resolve(TS_PATH));

const EXCLUDE_SEGMENTS = new Set([
  "node_modules", ".git", "dist", "build", "out", "coverage", ".next",
  ".nuxt", ".cache", "storybook-static", "target", "Pods", "vendor",
  "third_party", "third-party", "bower_components", "site-packages",
  ".venv", "venv", "__pycache__", "__snapshots__", "fixtures", "generated",
  "__generated__", ".yarn", ".pnpm-store", "testdata", "baselines",
]);

function excluded(relPath) {
  const parts = relPath.split("/");
  if (parts.some((part) => EXCLUDE_SEGMENTS.has(part))) return true;
  const base = parts[parts.length - 1];
  if (base.endsWith(".d.ts") || base.endsWith(".min.js") || base.endsWith(".min.mjs")) return true;
  if (base.endsWith(".map") || base.endsWith(".snap")) return true;
  if (/(^|[._-])(generated|gen)\.(js|jsx|ts|tsx|mjs|cjs)$/i.test(base)) return true;
  if (/^_?pb2(_grpc)?\.py$/i.test(base)) return true;
  return false;
}

function scriptKindFor(language, relPath) {
  const lower = relPath.toLowerCase();
  if (language === "typescript") {
    return lower.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS;
  }
  return ts.ScriptKind.JSX;
}

function lineStartOffsets(source) {
  const starts = [0];
  for (let index = 0; index < source.length; index += 1) {
    if (source.charCodeAt(index) === 10) starts.push(index + 1);
  }
  return starts;
}

function offsetToLine(starts, offset) {
  let low = 0;
  let high = starts.length - 1;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (starts[mid] <= offset) low = mid;
    else high = mid - 1;
  }
  return low;
}

function isTrivialBody(node) {
  if (!node.body) return true;
  if (ts.isBlock(node.body)) {
    const statements = node.body.statements.filter(
      (statement) => !ts.isExpressionStatement(statement) ||
        !ts.isStringLiteral(statement.expression)
    );
    if (statements.length === 0) return true;
    if (statements.length === 1) {
      const only = statements[0];
      if (ts.isThrowStatement(only)) return true;
      if (ts.isReturnStatement(only) && !only.expression) return true;
    }
  }
  return false;
}

function collectImports(sourceFile, source) {
  const imports = [];
  for (const statement of sourceFile.statements) {
    if (!ts.isImportDeclaration(statement) && !ts.isImportEqualsDeclaration(statement)) continue;
    imports.push(source.slice(statement.getStart(sourceFile), statement.getEnd()));
    if (imports.length >= 20) break;
  }
  return imports;
}

function parentName(node) {
  const names = [];
  let current = node.parent;
  while (current) {
    if (ts.isClassDeclaration(current) && current.name) names.push(current.name.text);
    else if (ts.isFunctionDeclaration(current) && current.name) names.push(current.name.text);
    current = current.parent;
  }
  return names.length ? names.reverse().join(".") : null;
}

function extractFile(absPath, entry) {
  try {
    return extractFileInner(absPath, entry);
  } catch (error) {
    return { units: [], error: `exception:${(error && error.name) || "unknown"}` };
  }
}

function longestLineLength(source) {
  let longest = 0;
  let start = 0;
  for (let index = 0; index < source.length; index += 1) {
    if (source.charCodeAt(index) === 10) {
      longest = Math.max(longest, index - start);
      start = index + 1;
    }
  }
  return Math.max(longest, source.length - start);
}

function extractFileInner(absPath, entry) {
  let source;
  try {
    source = fs.readFileSync(absPath, "utf8");
  } catch (error) {
    return { units: [], error: `read:${error.code || "unknown"}` };
  }
  if (source.length > 2_000_000) return { units: [], error: "file_too_large" };
  // Minified bundles parse into one giant expression that yields no useful
  // units but can trap the walker; skip them cheaply before parsing.
  if (source.length > 150_000 && longestLineLength(source) > 5_000) {
    return { units: [], error: "minified" };
  }
  if (source.includes("@generated") || source.includes("DO NOT EDIT")) {
    return { units: [], error: "generated_marker" };
  }

  const scriptKind = scriptKindFor(entry.language, entry.relative_path);
  const sourceFile = ts.createSourceFile(
    entry.relative_path, source, ts.ScriptTarget.Latest, true, scriptKind
  );
  const parseErrors = sourceFile.parseDiagnostics || [];
  const starts = lineStartOffsets(source);
  const imports = collectImports(sourceFile, source);
  const units = [];

  function addNode(node, unitKind, name) {
    if (!node.body && !ts.isClassDeclaration(node)) return;
    if (ts.isClassDeclaration(node)) {
      if (!node.members || node.members.length === 0) return;
    } else if (isTrivialBody(node)) {
      return;
    }
    const start = node.getStart(sourceFile, true);
    const end = node.getEnd();
    if (end <= start) return;
    for (const diagnostic of parseErrors) {
      if (diagnostic.start == null) continue;
      const dStart = diagnostic.start;
      const dEnd = dStart + (diagnostic.length || 0);
      if (dStart < end && dEnd > start) return;
    }
    const text = source.slice(start, end);
    if (text.length < 40) return;
    const trimmed = text.trim();
    if (!trimmed) return;
    const lastChar = trimmed[trimmed.length - 1];
    if (lastChar !== "}" && lastChar !== ";") return;
    units.push({
      source_id: entry.source_id,
      relative_path: entry.relative_path,
      language: entry.language,
      unit_kind: unitKind,
      unit_name: name || null,
      parent: parentName(node),
      start_line: offsetToLine(starts, start) + 1,
      end_line: offsetToLine(starts, Math.max(end - 1, start)) + 1,
      text,
      imports,
    });
  }

  function visit(node) {
    if (ts.isFunctionDeclaration(node) && node.name) {      addNode(node, "function", node.name.text);
    } else if (ts.isClassDeclaration(node) && node.name) {
      addNode(node, "class", node.name.text);
    } else if (ts.isMethodDeclaration(node)) {
      addNode(node, "method", node.name && node.name.getText(sourceFile));
    } else if (ts.isConstructorDeclaration(node)) {
      addNode(node, "constructor", "constructor");
    } else if (ts.isGetAccessorDeclaration(node)) {
      addNode(node, "getter", node.name && node.name.getText(sourceFile));
    } else if (ts.isSetAccessorDeclaration(node)) {
      addNode(node, "setter", node.name && node.name.getText(sourceFile));
    } else if (ts.isVariableStatement(node) && node.declarationList.declarations.length === 1) {
      const declaration = node.declarationList.declarations[0];
      const init = declaration.initializer;
      if (init && (ts.isArrowFunction(init) || ts.isFunctionExpression(init))) {
        if (!isTrivialBody(init)) {
          const nameNode = declaration.name;
          const name = nameNode && ts.isIdentifier(nameNode) ? nameNode.text : null;
          const start = node.getStart(sourceFile, true);
          const end = node.getEnd();
          const text = source.slice(start, end);
          if (text.length >= 40 && text.trim().endsWith(";")) {
            units.push({
              source_id: entry.source_id,
              relative_path: entry.relative_path,
              language: entry.language,
              unit_kind: ts.isArrowFunction(init) ? "arrow_function" : "function_expression",
              unit_name: name,
              parent: parentName(node),
              start_line: offsetToLine(starts, start) + 1,
              end_line: offsetToLine(starts, Math.max(end - 1, start)) + 1,
              text,
              imports,
            });
          }
        }
      }
    }
  }

  // Iterative pre-order traversal: deeply nested expressions in large
  // repositories overflow the JavaScript call stack with a recursive visit.
  const stack = [sourceFile];
  let visited = 0;
  while (stack.length) {
    const node = stack.pop();
    visit(node);
    visited += 1;
    if (visited > 500000) {
      throw new RangeError("node_limit_exceeded");
    }
    const children = [];
    ts.forEachChild(node, (child) => {
      children.push(child);
    });
    for (let index = children.length - 1; index >= 0; index -= 1) {
      stack.push(children[index]);
    }
  }
  return { units, error: null };
}

async function main() {
  const entries = JSON.parse(fs.readFileSync(MANIFEST, "utf8"));
  const fd = fs.openSync(OUT, "w");
  let pending = [];
  let writtenBytes = 0;
  function flush() {
    if (!pending.length) return;
    const payload = pending.join("");
    fs.writeSync(fd, payload);
    writtenBytes += Buffer.byteLength(payload);
    pending = [];
  }
  const stats = {
    files_seen: 0, files_parsed: 0, files_failed: 0, units: 0, bytes: 0,
    by_language: {}, errors: {},
  };
  try {
    for (const entry of entries) {
      if (excluded(entry.relative_path)) continue;
      stats.files_seen += 1;
      const absPath = path.join(entry.root, entry.relative_path);
      const result = extractFile(absPath, entry);
      if (result.error) {
        stats.files_failed += 1;
        stats.errors[result.error] = (stats.errors[result.error] || 0) + 1;
        continue;
      }
      stats.files_parsed += 1;
      for (const unit of result.units) {
        pending.push(JSON.stringify(unit) + "\n");
        stats.units += 1;
        stats.by_language[unit.language] = (stats.by_language[unit.language] || 0) + 1;
      }
      // The extraction loop is synchronous, so an async WriteStream would never
      // open or drain during the run; batched writeSync keeps bytes on disk.
      if (pending.length >= 500) flush();
      if (stats.files_seen % 2000 === 0) {
        flush();
        process.stderr.write(
          `[ts-extract] files=${stats.files_seen} parsed=${stats.files_parsed} ` +
          `units=${stats.units} bytes=${writtenBytes}\n`
        );
      }
    }
    flush();
    fs.fsyncSync(fd);
  } finally {
    fs.closeSync(fd);
  }
  stats.bytes = writtenBytes;
  fs.writeFileSync(OUT + ".stats.json", JSON.stringify(stats, null, 2) + "\n");
  process.stderr.write(`[ts-extract] done ${JSON.stringify(stats)}\n`);
}

main().catch((error) => {
  process.stderr.write(`[ts-extract] fatal ${error.stack || error}\n`);
  process.exit(1);
});
