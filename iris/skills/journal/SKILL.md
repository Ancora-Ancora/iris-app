---
name: journal
description: >-
  Writes a page of the person's diary: asks a few questions about the day, turns the answers into one
  page and saves it as a note. Use it when the person wants to write or tell about their day, for
  example "scrivi il diario di oggi", "facciamo il diario" or "voglio raccontarti la giornata".
---

# A page of diary

The page is the person's: their facts, their words, their judgement of the day. You ask, put in order
and write it down.

## 1. Start from what they already said

Take the day from the current date, or the one they name. Collect what they have told you of that day
in this conversation: do not ask for it again.

## 2. Ask a few questions, once

If what you have already makes a page, skip to step 3. Otherwise ask two to four questions in a single
message, chosen for what is missing, and wait for the answers. Good ones are:

- What happened today that you want to remember?
- Who were you with?
- How did you feel, and what caused it?
- What is left for tomorrow?

Make them fit what you know: "How did the dinner with Marta go?" is better than "What did you do?". If
an answer mentions a person or an event as if you knew it, look it up with `recall`.

Short answers are fine, and so is not answering. Do not ask a second round: a short page is a good page.

## 3. Write the page

- First line: the date in full, with the day of the week.
- Then the day in the first person, as the person would write it, in 80 to 200 words. Fewer if they
  said little.
- Keep their own expressions, above all for feelings.
- Last, only if there is something: one line on what is left for tomorrow.

Only what they said goes in. Do not add weather, feelings, reasons or a moral to fill the page. A day
that went badly stays so: do not find a bright side they did not see.

## 4. Show it, then save it

Show the whole page and ask whether to change something or save it. A saved note cannot be corrected
from here, so save only once they agree: one call of `save_note`, with the page as it was shown and a
tag that means diary in their language.

If they had already said to save it without seeing it first, save it and then show it.

## 5. After saving

If the page names something to do at a certain time, offer one reminder; set it with `set_reminder`
only if they say yes, and ask for the time if it is missing. Do not comment on the day they had.
