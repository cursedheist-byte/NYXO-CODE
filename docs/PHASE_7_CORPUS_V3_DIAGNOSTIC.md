# Phase 7 — Corpus v3 pre-training diagnostic

Generated: 2026-11-06T11:00:33.936067+00:00
Overall: **PASS**

## Checks

| Check | Result |
| --- | --- |
| `repo_split_matches_24_18_18` | PASS |
| `no_source_spans_splits` | PASS |
| `repo_counts_match_split_assignment` | PASS |
| `train_records` | PASS |
| `validation_records` | PASS |
| `test_records` | PASS |
| `token_sample` | PASS |
| `no_internal_eos` | PASS |
| `python_units_reparse` | PASS |
| `js_ts_units_complete` | PASS |
| `source_span_sample` | PASS |
| `split_consistency` | PASS |
| `boundary_endings` | PASS |
| `fit_rate` | PASS |
| `record_counts_match_split_assignment` | PASS |
| `python_indentation_preserved` | PASS |
| `no_mixed_scope_context` | PASS |

## Measured data

- Repository-level split: `{'test': 18, 'train': 24, 'validation': 18}`
- Record-level split: `{'train': 266758, 'validation': 63245, 'test': 30668}`
- Oversize retained (not trained): 111581 (32428 contain a nested unit that fits)
- Trainable tokens: 33,876,312
- Token length median / p90 / p99 / max: 80 / 195 / 249 / 256
- EOS density: 10.6467 per 1k tokens
- Units by language: `{'python': 113153, 'javascript': 64697, 'typescript': 182821}`
- Units by kind: `{'function': 116824, 'async_function': 1661, 'method': 161807, 'class': 29591, 'arrow_function': 26612, 'constructor': 10789, 'getter': 11288, 'function_expression': 876, 'setter': 1223}`
- Units with a real docstring/JSDoc: 43364 of 360671 (0.1202)
- Python units that are indented *and* prefixed with import context: 0 (0.0)

## EOS and boundary policy

Every training record is one complete syntactic unit (function, method, class, arrow function, constructor or accessor). The tokenizer adds exactly one `<eos>` after the unit's final newline; no fixed-size chunking or mid-statement truncation is used. Units longer than 256 tokens are stored in `oversize.jsonl` and are not trained on in this controlled 256-context experiment.

## Failures

```json
{
  "tokenizer": [
    {
      "sample_id": "92a59ed1906845c68dbd36b4f734ef76:cd33957b1235:57-72",
      "error": "roundtrip",
      "expected_tail": ".XViewCallableObject/\">'\n            \"/xview/callable_object_without_xview/</a></h3>\",\n            html=True,\n        )\n",
      "decoded_tail": ".XViewCallableObject/\">'\n            \"/xview/callable_object_without_xview/</a></h3>\",\n            html=True,\n        )\n"
    },
    {
      "sample_id": "92a59ed1906845c68dbd36b4f734ef76:ba1b4edd4f0e:154-167",
      "error": "roundtrip",
      "expected_tail": "s</code>, didn\u2019t match any \"\n            \"of these.</p>\",\n            status_code=404,\n            html=True,\n        )\n",
      "decoded_tail": "-in-urls, didn\u2019t match any \"\n            \"of these.</p>\",\n            status_code=404,\n            html=True,\n        )\n"
    },
    {
      "sample_id": "0735f596578b45f7901c0021fa5e27cc:0589b178d153:39-61",
      "error": "roundtrip",
      "expected_tail": "ght-2 top-2\"\n      >\n        {icon}\n      </Button>\n      <code className=\"text-xs p-3\">{code}</code>\n    </pre>\n  );\n}\n",
      "decoded_tail": "lute right-2 top-2\"\n      >\n        {icon}\n      </Button>\n      <code className=\"text-xs p-3\">{code}\n    </pre>\n  );\n}\n"
    },
    {
      "sample_id": "0735f596578b45f7901c0021fa5e27cc:336da54ea84d:12-23",
      "error": "roundtrip",
      "expected_tail": "}\n        <code>{`ensureStatic`}</code>, because it blocks the shell.\n      </p>\n      <Navigation />\n    </main>\n  )\n}\n",
      "decoded_tail": "rdless of{' '}\n        {`ensureStatic`}, because it blocks the shell.\n      </p>\n      <Navigation />\n    </main>\n  )\n}\n"
    },
    {
      "sample_id": "0735f596578b45f7901c0021fa5e27cc:d90a49111718:8-18",
      "error": "roundtrip",
      "expected_tail": "bleDevValidation: true</code>, so\n        validation is disabled in dev but runs in build.\n      </p>\n    </main>\n  )\n}\n",
      "decoded_tail": "le_disableDevValidation: true, so\n        validation is disabled in dev but runs in build.\n      </p>\n    </main>\n  )\n}\n"
    },
    {
      "sample_id": "0735f596578b45f7901c0021fa5e27cc:8c528ae59fcb:13-29",
      "error": "roundtrip",
      "expected_tail": "a in the page itself, because a static page\n        with a dynamic vieport is not allowed.\n      </p>\n    </main>\n  )\n}\n",
      "decoded_tail": "a in the page itself, because a static page\n        with a dynamic vieport is not allowed.\n      </p>\n    </main>\n  )\n}\n"
    },
    {
      "sample_id": "0735f596578b45f7901c0021fa5e27cc:cebe344ae192:41-58",
      "error": "roundtrip",
      "expected_tail": "'}\n        <span id=\"explicit-low-expire\">{`explicit-low-expire: ${await lowExpire()}`}</span>\n      </p>\n    </>\n  )\n}\n",
      "decoded_tail": "'}\n        <span id=\"explicit-low-expire\">{`explicit-low-expire: ${await lowExpire()}`}</span>\n      </p>\n    </>\n  )\n}\n"
    },
    {
      "sample_id": "18e05c96346b40d6950c60ecc5e86d9b:762278db5cf7:1803-1813",
      "error": "roundtrip",
      "expected_tail": "ser}\"\n\n    rv = client.get(\"/\", \"http://mitsuhiko.localhost.localdomain/\")\n    assert rv.data == b\"index for mitsuhiko\"\n",
      "decoded_tail": "ser}\"\n\n    rv = client.get(\"/\", \"http://mitsuhiko.localhost.localdomain/\")\n    assert rv.data == b\"index for mitsuhiko\"\n"
    },
    {
      "sample_id": "18e05c96346b40d6950c60ecc5e86d9b:01ba93b1a88c:1816-1826",
      "error": "roundtrip",
      "expected_tail": "\n\n    rv = client.get(\"/\", \"http://mitsuhiko.localhost.localdomain:3000/\")\n    assert rv.data == b\"index for mitsuhiko\"\n",
      "decoded_tail": "\n\n    rv = client.get(\"/\", \"http://mitsuhiko.localhost.localdomain:3000/\")\n    assert rv.data == b\"index for mitsuhiko\"\n"
    },
    {
      "sample_id": "18e05c96346b40d6950c60ecc5e86d9b:ecb3855c8ab2:1808-1810",
      "error": "roundtrip",
      "expected_tail": "    @app.route(\"/\", subdomain=\"<user>\")\n    def index(user):\n        return f\"index for {user}\"\n",
      "decoded_tail": "    @app.route(\"/\", subdomain=\"\")\n    def index(user):\n        return f\"index for {user}\"\n"
    },
    {
      "sample_id": "d996ae9229c543bcb098aa29cbea5577:4ff0ff1383a7:23-25",
      "error": "roundtrip",
      "expected_tail": " { parts: ReadonlyArray<ApiPart> }) {\n  return <code className=\"api-type roboto-mono\">{renderApiParts(parts)}</code>;\n}\n",
      "decoded_tail": "arts }: { parts: ReadonlyArray<ApiPart> }) {\n  return <code className=\"api-type roboto-mono\">{renderApiParts(parts)};\n}\n"
    },
    {
      "sample_id": "5f123f600de74fa0897d41bb3168c89e:aff4fd60f3db:12-26",
      "error": "roundtrip",
      "expected_tail": "tro}>\n          To get started, edit <code>src/App.js</code> and save to reload.\n        </p>\n      </div>\n    );\n  }\n}\n",
      "decoded_tail": "me={styles.intro}>\n          To get started, edit src/App.js and save to reload.\n        </p>\n      </div>\n    );\n  }\n}\n"
    },
    {
      "sample_id": "013e13e74664431fa83d2daa350bdcea:3af2ad5a11df:67-73",
      "error": "roundtrip",
      "expected_tail": "function Greeting() {\r\n  return (\r\n    <p>\r\n      Hello from within an <code>&lt;iframe&gt;</code>!\r\n    </p>\r\n  );\r\n}\n",
      "decoded_tail": "function Greeting() {\r\n  return (\r\n    <p>\r\n      Hello from within an &lt;iframe&gt;!\r\n    </p>\r\n  );\r\n}\n"
    }
  ],
  "boundary": [
    {
      "sample_id": "92a59ed1906845c68dbd36b4f734ef76:9c944ec70dbe:5-19",
      "language": "python",
      "kind": "function",
      "path": "django/contrib/admin/views/decorators.py",
      "last_line": "    return actual_decorator"
    },
    {
      "sample_id": "92a59ed1906845c68dbd36b4f734ef76:17616ff592a4:74-88",
      "language": "python",
      "kind": "function",
      "path": "django/contrib/auth/decorators.py",
      "last_line": "    return actual_decorator"
    },
    {
      
```
