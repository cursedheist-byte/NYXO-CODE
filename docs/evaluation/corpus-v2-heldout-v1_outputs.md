# corpus-v2-heldout-v1 generated outputs

Task file: `docs/evaluation/corpus-v2-heldout-v1_tasks.jsonl`
Checkpoint: `C:\Users\Antplay\NYXO-CODE\studio\workspace\runs\3e00f898b6fe4b3e9aa46aace844bb68\checkpoint_step_00004905.pt`
Decoding: greedy, max_new_tokens=96

No generated code was executed.

## heldout-python-001 (code_completion, python)

Origin: corpus-v2 test split

Prompt:
```
    try:
        if args.path == "-":
            json_data = sys.stdin.read()
        else:
            json_data = Path(args.path).read_text()

```

Expected:
```
    except Exception as error:
```

Generated completion:
```
            .________________________________________________________________________________________
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (invalid syntax at line 6)
- delimiter_balance_heuristic: True

## heldout-python-002 (code_completion, python)

Origin: corpus-v2 test split

Prompt:
```
def hashlib(context):
    if isinstance(context.call_function_name_qual, str):
        qualname_list = context.call_function_name_qual.split(".")

```

Expected:
```
        func = qualname_list[-1]
```

Generated completion:
```
    ...............mand('test.commmmon')
    .........................................................
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (invalid syntax at line 4)
- delimiter_balance_heuristic: True

## heldout-python-003 (code_completion, python)

Origin: corpus-v2 test split

Prompt:
```
        print("usage: proxy {enable,disable,status}", file=sys.stderr)



```

Expected:
```
def cmdline(*items):
```

Generated completion:
```
      "The " "The mas model model model model model model model model model model model model model model model model model model model mode
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (unexpected indent at line 1)
- delimiter_balance_heuristic: False

## heldout-python-004 (code_completion, python)

Origin: corpus-v2 test split

Prompt:
```
        Text('More Information', style=STYLE_SWITCH),
        LEFT_INDENT_2,
    )

```

Expected:
```
    yield Padding(
```

Generated completion:
```
    // The move move move move move mote minal model model model model model model model model model model model model model model mode
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (unexpected indent at line 1)
- delimiter_balance_heuristic: False

## heldout-javascript-005 (code_completion, javascript)

Origin: corpus-v2 test split

Prompt:
```
    isModalShowing: false,
    setIsModalShowing,

```

Expected:
```
    environmentNames: null,
```

Generated completion:
```
      session: IContentService.setEditor(sessionService, IContentService, IContext, IContentService, IContext, IContentService, IContext,
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (C:\Users\Antplay\NYXO-CODE\docs\evaluation\tmpjjx6wsx8.mjs:3
  session: IContentService.setEditor(sessionService, IContentService, IContext, IContentService, IContext, IContentService, IContext,
         ^

SyntaxError: Unexpected token ':'
    at checkSyntax (node:internal/main/check_syntax:84:5)

Node.js v24.21.0)
- delimiter_balance_heuristic: False

## heldout-javascript-006 (code_completion, javascript)

Origin: corpus-v2 test split

Prompt:
```
  return line.trim() === '';
}

function firstNonWhitespaceIndex(line) {

```

Expected:
```
  const match = /\S/u.exec(line);
```

Generated completion:
```
	return undefined;

	return undefined;

}

```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (C:\Users\Antplay\NYXO-CODE\docs\evaluation\tmptaovx9lb.mjs:1
  return line.trim() === '';
  ^^^^^^

SyntaxError: Illegal return statement
    at checkSyntax (node:internal/main/check_syntax:84:5)

Node.js v24.21.0)
- delimiter_balance_heuristic: False

## heldout-javascript-007 (code_completion, javascript)

Origin: corpus-v2 test split

Prompt:
```
  console.log('treeshaken baz6')
}
export const removed = () => {

```

Expected:
```
  console.log('treeshaken removed')
```

Generated completion:
```
	return ('commmand', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (C:\Users\Antplay\NYXO-CODE\docs\evaluation\tmps7v1d9zn.mjs:2
}
^

SyntaxError: Unexpected token '}'
    at checkSyntax (node:internal/main/check_syntax:84:5)

Node.js v24.21.0)
- delimiter_balance_heuristic: False

## heldout-javascript-008 (code_completion, javascript)

Origin: corpus-v2 test split

Prompt:
```
// Copyright (c) Meta Platforms, Inc. and affiliates.. All Rights Reserved.

const user = jest.createMockFromModule('../user');


```

Expected:
```
user.getAuthenticated = () => ({
```

Generated completion:
```
const IContent = IContentService.commmon.commmon.commmon.commmon.commmmon.common.mon.model.model('..../..../../../.../.
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (C:\Users\Antplay\NYXO-CODE\docs\evaluation\tmppjmy_2gi.mjs:5
const IContent = IContentService.commmon.commmon.commmon.commmon.commmmon.common.mon.model.model('..../..../../../.../.
                                                                                                 ^^^^^^^^^^^^^^^^^^^^^^

SyntaxError: Invalid or unexpected token
    at checkSyntax (node:internal/main/check_syntax:84:5))
- delimiter_balance_heuristic: False

## heldout-typescript-009 (code_completion, typescript)

Origin: corpus-v2 test split

Prompt:
```
    console.error('  '.repeat(depth) + dep)
    const deps = dependencies[dep]
    if (deps && !dep.includes('node_modules')) {

```

Expected:
```
      printTree(deps, depth + 1, seen)
```

Generated completion:
```
        (!commmands.commmmands.commmon.commmmmon.model.model.map('commmmon')
          ..........................
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (typescript_compiler_unavailable)
- delimiter_balance_heuristic: False

## heldout-typescript-010 (code_completion, typescript)

Origin: corpus-v2 test split

Prompt:
```
export const importMetaResolveWithCustomHookString: string = /* js */ `

  (() => {

```

Expected:
```
    const resolve = 'resolve'
```

Generated completion:
```
		const session = session = undefined;
			const session = undefined;
		const session = undefined;
		const session = undefined;
		const session = undefined;
		const 
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (typescript_compiler_unavailable)
- delimiter_balance_heuristic: False

## heldout-typescript-011 (code_completion, typescript)

Origin: corpus-v2 test split

Prompt:
```
    throw new GraphQLError(
      'Subscription field must return Async Iterable. ' +
        `Received: ${inspect(result)}.`,
    );
  }


```

Expected:
```
  return result;
```

Generated completion:
```
}

```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (typescript_compiler_unavailable)
- delimiter_balance_heuristic: False

## heldout-typescript-012 (code_completion, typescript)

Origin: corpus-v2 test split

Prompt:
```
    } else if (input > 1) {
      return Math.floor(input);
    } else {
      throw new Error('Unexpected numerical input');
    }
  }


```

Expected:
```
  throw new Error('Unexpected input');
```

Generated completion:
```
}

```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (typescript_compiler_unavailable)
- delimiter_balance_heuristic: False

## probe-generation-python-001 (code_generation, python)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Write a Python function add(a, b) that returns the sum of two numbers.
```

Expected:
```
return
```

Generated completion:
```
 The The mote mote move move move mote mote mote mote mote mote mote mote mote mote mote mote mote mo
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (unexpected indent at line 1)
- delimiter_balance_heuristic: True

## probe-generation-javascript-001 (code_generation, javascript)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Write a JavaScript function add(a, b) that returns the sum of two numbers.
```

Expected:
```
return
```

Generated completion:
```
 The The mote moved move mote move mote mote mote mote mote mote mote mote mote mote mote mote mote m
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (C:\Users\Antplay\NYXO-CODE\docs\evaluation\tmpaxsi29k5.mjs:1
 The The mote moved move mote move mote mote mote mote mote mote mote mote mote mote mote mote mote m
     ^^^

SyntaxError: Unexpected identifier 'The'
    at checkSyntax (node:internal/main/check_syntax:84:5)

Node.js v24.21.0)
- delimiter_balance_heuristic: True

## probe-generation-typescript-001 (code_generation, typescript)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Write a TypeScript function add(a: number, b: number): number that returns a + b.
```

Expected:
```
return
```

Generated completion:
```
................................................................................................
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (typescript_compiler_unavailable)
- delimiter_balance_heuristic: True

## probe-generation-python-csv-001 (code_generation, python)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Write a Python function that reads a CSV file and returns its header row.
```

Expected:
```
def
```

Generated completion:
```
 The The is is is only is itsing its is one one one one one modely modely model model model model model model model model model model model
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (unexpected indent at line 1)
- delimiter_balance_heuristic: True

## probe-understanding-english-001 (requirement_extraction, text)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Extract the explicit requirements from: Build a small web store with login and an admin area for managing products. Do not invent unspecified technologies.
```

Expected:
```
admin
```

Generated completion:
```


### Instantialize

### Instantialize

### IContent

### IContent


### IContent


#### IContent



#### IContent



```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (not_applicable)
- delimiter_balance_heuristic: True

## probe-understanding-hinglish-001 (intent_extraction, text)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Is nirdesh ka coding objective batao: "Python mein CSV file padho aur invalid rows ko alag report karo."
```

Expected:
```
Python
```

Generated completion:
```
, "Chat "Chat " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " " 
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (not_applicable)
- delimiter_balance_heuristic: True

## probe-explanation-python-001 (code_explanation, python)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Explain what this Python function does:

def f(xs):
    return sum(xs) / len(xs)
```

Expected:
```
average
```

Generated completion:
```
 {
      (!defined) {
              session.default.toEqual(', 1);
                  if ('this model') {
                      selected.t('tool')
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (not_applicable)
- delimiter_balance_heuristic: False

## probe-explanation-javascript-001 (code_explanation, javascript)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Explain what this JavaScript function does:

function f(xs) { return xs.reduce((a, b) => a + b, 0); }
```

Expected:
```
sum
```

Generated completion:
```

}

```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (not_applicable)
- delimiter_balance_heuristic: False

## probe-debugging-python-001 (debugging, python)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Find and fix the bug in this function:

def double(x):
    x * 2
```

Expected:
```
return
```

Generated completion:
```
 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: False (unexpected indent at line 1)
- delimiter_balance_heuristic: True

## probe-debugging-javascript-001 (debugging, javascript)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Find and fix the bug in this function:

function double(x) {
  x * 2;
}
```

Expected:
```
return
```

Generated completion:
```


```

- non_empty: False
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (empty_completion)
- delimiter_balance_heuristic: True

## probe-debugging-typescript-001 (debugging, typescript)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Find and fix the type error in this function:

function double(x: number) {
  return x * "2";
}
```

Expected:
```
number
```

Generated completion:
```


```

- non_empty: False
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (empty_completion)
- delimiter_balance_heuristic: True

## probe-multifile-consistency-001 (repository_engineering, text)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Given these files, name one cross-file consistency risk before merging:

frontend/login.ts calls POST /login
backend/auth.py handles /login and returns a token
schema.sql defines users(id, email, password_hash)
```

Expected:
```
login
```

Generated completion:
```
 {
	return [];
	}

```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (not_applicable)
- delimiter_balance_heuristic: True

## probe-multifile-order-001 (repository_engineering, text)

Origin: original synthetic probe; not sampled from corpus-v2

Prompt:
```
Given these files, what is the correct initialization order?

config.py defines DATABASE_URL
db.py imports config and opens a connection
main.py imports both
```

Expected:
```
config
```

Generated completion:
```
er IContext IContents IConfiguration IContext IConfiguration IConfiguration IConfiguration IConfiguration, IConfiguration, IConfigurationConfiguration, 
```

- non_empty: True
- strict_exact: False
- first_line_match: False
- expected_contained: False
- syntax_valid: None (not_applicable)
- delimiter_balance_heuristic: True
