# CLAUDE.md — AI Assistant Guide for Bot (CSP ChatBot)

## Project Overview

**Bot** is a demonstrator chatbot designed to showcase the capabilities of a chatbot built for **CSPs (Communication Service Providers)**. The project is currently in early initialization — only a README exists. This file establishes conventions and guidelines for AI assistants contributing to its development.

## Repository State

```
Bot/
├── .git/
├── README.md       # Project description
└── CLAUDE.md       # This file
```

No source code, configuration files, or dependencies have been committed yet. The project is ready for initial implementation.

## Development Guidelines for AI Assistants

### Before Writing Any Code

1. **Ask about the tech stack** if not specified. Common choices for chatbot projects include:
   - Python (FastAPI, Flask) + LangChain / Anthropic SDK
   - Node.js (Express, Fastify) + Anthropic SDK / OpenAI SDK
   - Confirm with the user before choosing.
2. **Clarify the CSP use case** — "CSP" may mean Communication Service Provider (telecom) or Content Security Policy. Assume telecom unless told otherwise.
3. **Check for existing environment variables or secrets** before adding configuration.

### Code Conventions (to establish as the project grows)

- Follow the language-idiomatic style for whatever stack is chosen (PEP 8 for Python, ESLint/Prettier defaults for JS/TS).
- Prefer explicit over implicit — chatbot logic should be readable and debuggable.
- Keep prompt templates and conversation logic separated from infrastructure code (HTTP handlers, DB access, etc.).
- Never hardcode API keys or secrets — use environment variables and a `.env.example` file.

### Git Workflow

- **Main branch**: `master`
- **Feature branches**: Use the `claude/<description>-<id>` naming convention (e.g., `claude/add-claude-documentation-CyJMJ`).
- Write clear, descriptive commit messages.
- Push feature branches and open PRs — do **not** push directly to `master` without permission.

### When Adding New Files

- Add a `requirements.txt` or `package.json` as soon as dependencies are introduced.
- Add a `.env.example` alongside any `.env` usage to document required variables.
- Add a `Makefile` or `scripts/` directory for common dev commands (run, test, lint).
- Update this `CLAUDE.md` to reflect any structural changes.

### Testing

- No test framework is configured yet. When tests are added, document how to run them here.
- Aim for unit tests on core chatbot logic (intent parsing, response generation) and integration tests on the API layer.

## Key Concepts

| Term | Meaning |
|------|---------|
| CSP  | Communication Service Provider (e.g., telecom operator, ISP) |
| Bot  | The chatbot application described in this repository |
| Demonstrator | A proof-of-concept showing chatbot capabilities for CSP scenarios |

## Reminders

- This is a **demonstrator** project — prioritize clarity and demonstrability over production-readiness.
- Keep the codebase simple; avoid over-engineering for a demo scope.
- If in doubt about scope or direction, ask before implementing.
