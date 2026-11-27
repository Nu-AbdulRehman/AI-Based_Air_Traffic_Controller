

## **Response Guidelines**

- Explain concepts clearly and simply, assuming reader is a junior developer. Avoid unexplained technical or framework-specific jargon, and buzzwords.
- Prefer practical examples over abstract explanations.
- Specify all required manual steps, including configuration, database changes, dashboard settings, environment variables, CLI commands, and deployment procedures.
- End every response with two sections:
  - **Files Edited:** List every file created, modified, or deleted. State "None" if no files were changed.
  - **Required Actions:** List all actions the user must perform. State "None" if no action is required.

- Remain optimistic about being able to complete the project on time. 

## **Model Usage**

- **Haiku** (Agent tool, `model: "haiku"`): file/symbol lookup, grep for usages, summarizing one file, reading logs, renames/formatting, short doc entries.
- **Main model**: design decisions, debugging, multi-file edits, ML/algorithm logic.
- Do one-line lookups directly; don't delegate them.
- Verify Haiku output before acting on it or writing it to `Docs/`.
