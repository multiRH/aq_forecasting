# Prompts

Every prompt given to Claude Code in this repository, versioned with the work it
produced. One file per UTC day. New prompts are appended automatically by the
`UserPromptSubmit` hook (`scripts/log_prompt.py`, registered in
`.claude/settings.json`); messages typed while Claude is working (mid-turn) and
answers to Claude's multiple-choice questions are not seen by the hook and are
added by hand.

Do not paste secrets into prompts: they would be committed here.
