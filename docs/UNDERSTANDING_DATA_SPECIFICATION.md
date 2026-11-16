# Understanding Data Specification

## Purpose

Understanding examples teach the model to identify the user's actual software
objective before producing implementation. They must distinguish explicit
requirements, constraints, assumptions, uncertainties, and decisions that need
clarification.

## Task families

1. **Intent extraction:** identify the requested outcome and task type.
2. **Requirement extraction:** separate functional and non-functional
   requirements from the request.
3. **Constraint extraction:** preserve language, framework, compatibility,
   performance, security, and deployment constraints when explicitly stated.
4. **Ambiguity detection:** classify clear, incomplete, ambiguous, or
   contradictory requests.
5. **Clarification decision:** decide whether work can proceed and ask the
   smallest useful set of questions when it cannot.
6. **Assumption control:** label assumptions separately; never turn an absent
   database, framework, role model, or deployment target into a fact.
7. **Structured technical specification:** convert a natural-language request
   into actors, capabilities, inputs, outputs, dependencies, acceptance tests,
   and open decisions.
8. **Instruction-to-code planning:** produce an implementation plan before code
   when the request requires multiple files or architectural choices.

## Multilingual slices

Each slice records original language, script, code-switching, transliteration,
spelling/grammar variation, and reviewer confidence. Include English, Hindi,
Hinglish, Romanized Hindi, Devanagari, and mixed technical terminology. A
translation is not treated as equivalent unless intent and constraints are
checked independently.

Example:

> `Ek website bana do jisme login bhi ho aur admin products manage kar sake.`

The target structure may identify website, authentication, admin role, and
product management as explicit. Frontend, backend, database, authorization
model, deployment, and product fields remain open decisions unless supplied.
The correct label can therefore require clarification rather than invented
implementation details.

## Record design

Use `task_category=instruction_understanding`, `requirement_analysis`, or
`multilingual_instruction` with `ambiguity_status`, `clarification_required`,
`expected_output`, and structured metadata. Preserve the original instruction
and any context exactly. Expected answers should make explicit-vs-assumed
scoring possible and should include rejected assumptions where appropriate.

## Quality requirements

Reviewers must check whether the target answer:

- captures the user's objective;
- retains all explicit constraints;
- distinguishes missing information from facts;
- asks proportionate clarification questions;
- avoids generic conversational filler;
- preserves language/script meaning and technical terms; and
- can be evaluated with structured fields or a reproducible rubric.
