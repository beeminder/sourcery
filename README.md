## Sourcery

This is a utility to compile a document with all the exact prompts you used to build whatever thing you've vibe-coded.
The idea is that this the closest analog to actual source code that a vibe-coded app has, so it's worth faithfully capturing it.

Only the human-written words are default-visible.
You can click-to-expand to see AI replies you're curious about. 

More [on AGI Friday](https://agifriday.substack.com/p/sourcery-and-secret-cyborgs "Sourcery and Secret Cyborgs").

## Usage

`sourcery.py REPO_DIRECTORY OUTPUT.html [--open]`

## Sourcery Dogfood

See how this tool itself came to life at 
[sourcery.html](https://beeminder.github.io/sourcery/sourcery.html "Hosted on GitHub Pages").

## Multiple Humans

This works with any number of humans talking to any number of coding agents.
Running sourcery.py saves all your transcripts into a JSON file for you, named with your username, and merges it into a master sourcery.html which has everyone's transcripts.

## Up Next

- [DIR] Fail right away with the "no such directory" error rather than do all the work first.
- [DEF] Maybe the second command line argument could default to "sourcery.html" since that's the established convention now.
- [LTX] Let's display math properly with katex or mathjax or whatever.
- [CON] One of the mockups Claude showed had a summary of contributions from each human. Let's get that implemented.
- [FAV] Better favicon. A wizard hat or magic wand or something. Or that overlaid on some ones and zeros, as in source code.
- [WHO] Check what happens if you don't have gh installed, which it might need for getting your GitHub username. Maybe fall back to `whoami`? Any other problems people who aren't dreev might have when trying to run this for the first time?

- [TOK] We currently have "thought for" and "wall-clock time". Can we get token count as well?


## Other name ideas and scratch notes

`appocrypha`  
`codexegesis`  
