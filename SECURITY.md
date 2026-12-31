# Security and privacy

| Risk | What the project does |
|---|---|
| Personal data reaching an AI provider | Only averages of groups with 30 or more rows are sent. Group names are replaced by codes unless you reveal a column. |
| Instructions hidden inside a CSV | Cell text is not sent by default. The model can only return typed claims, which are examined like any other. |
| The AI inventing numbers or findings | The model cannot write text in the report. It returns claim ids and picks next steps from a fixed list. |
| Code execution | The model never supplies code or queries. |
| Reading other files through MCP | Only CSV files directly inside `COPILOT_DATA_DIR` can be opened. |
| Leaked keys or data in git | Keys come from the environment. `.gitignore` blocks key files and common data files except the synthetic example. |

## Know before you use it

- **Column names are sent.** Hide a column if its name is sensitive; it still takes part in the local
  checks, so its name can appear in your own report.
- **Averages can still reveal something.** Someone who combines overlapping groups, or a group where everyone
  has the same value, could work out an individual's figure. Do not treat the payload as anonymous.
- Start the app with `--server.address localhost`, as in the README. Without it, others on your network can
  open the app.
- Do not deploy it publicly with an API key set: visitors would spend your credit. Files uploaded to a public
  copy go to the hosting server, so use only synthetic or public data there.
- Do not load employer or customer data without permission from its owner, even with these safeguards.
