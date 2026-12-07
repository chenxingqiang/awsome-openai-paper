# Papers from OpenAI, Anthropic, and DeepSeek

A checked reading list for three labs that publish faster than most of us can read. Every row comes from a lab research page, a system card, an official repository, or an arXiv record that lists DeepSeek-AI as an author. Nothing here is filled in from memory.

Last checked: December 7, 2026.

## Start here

| Lab | The list | The spreadsheet | What you will find |
| --- | --- | --- | --- |
| OpenAI | [openai/README.md](openai/README.md) | [openai/data/openai_all_papers.csv](openai/data/openai_all_papers.csv) | 315 posts, 199 of them with a paper or system card |
| Anthropic | [anthropic/README.md](anthropic/README.md) | [anthropic/data/anthropic_papers.csv](anthropic/data/anthropic_papers.csv) | 223 research posts (58 with a paper link) and 23 system cards |
| DeepSeek | [deepseek/README.md](deepseek/README.md) | [deepseek/data/deepseek_papers.csv](deepseek/data/deepseek_papers.csv) | 27 arXiv papers, with code when the lab published it |

If you only want OpenAI entries that link a paper, open [openai/LATEST_OPENAI_PAPERS.md](openai/LATEST_OPENAI_PAPERS.md). The longer bibliography notes live in [openai/COMPLETE_OPENAI_BIBLIOGRAPHY.md](openai/COMPLETE_OPENAI_BIBLIOGRAPHY.md).

## Where things live

```
openai/           research index, category tables, and charts
anthropic/        research posts and system cards
deepseek/         papers and the repositories that ship them
paper_with_code/  older helper scripts
```

## How a link earns its place

`paper_link` is deliberately narrow. It is the “Read the paper” button on the post, the arXiv URL an official repository or a DeepSeek-AI author listing names, or, for an Anthropic system card, the card page or PDF itself. Citations inside an article stay in the article. When one post points at two PDFs, both links share the cell, separated by `;`.

- **OpenAI.** Posts after March 17, 2023 come from the [research index](https://openai.com/research/index/). Publication, research, science, and milestone posts are listed even when they have no separate PDF, including product announcements the lab filed there. Safety and release posts appear only when they link a paper or a system card.
- **Anthropic.** Research posts come from [anthropic.com/research](https://www.anthropic.com/research). System cards come from the [system card index](https://www.anthropic.com/system-cards). A card dated only by month stays dated by month.
- **DeepSeek.** A paper is included when arXiv lists DeepSeek-AI as an author, or when a repository in the [deepseek-ai](https://github.com/deepseek-ai) organization names that arXiv id as the paper.

## A few worth opening first

Not a ranking. Just a handful that show what each lab has put out recently, plus one older paper that still explains a lot.

| Date | Lab | Paper |
| --- | --- | --- |
| 2026-11-24 | OpenAI | [GPT-6 models demonstrate intrinsic protein-design capabilities](https://cdn.openai.com/pdf/gpt-6-a-universal-foundation-model-for-protein-biology.pdf) |
| 2026-11-20 | OpenAI | [MedChemBench](https://cdn.openai.com/pdf/09c4ec60-a32e-4652-837b-1811368a3bb0/medchembench-paper.pdf) |
| 2026-10-27 | Anthropic | [How AI agents shape experts’ judgment calls](https://assets.claude.com/519c17a5d23a794e8b6d50a854048d0b61e0d73a.pdf) |
| 2026-09-17 | DeepSeek | [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) |
| 2026-04-26 | DeepSeek | [DeepSeek-V4](https://arxiv.org/abs/2606.19348) |
| 2025-12-02 | DeepSeek | [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) |
| 2025-08-07 | OpenAI | [GPT-5 System Card](https://arxiv.org/abs/2601.03267) |
| 2025-01-22 | DeepSeek | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) |
| 2024-12-20 | OpenAI | [Deliberative alignment](https://arxiv.org/abs/2412.16339) |
| 2022-12-15 | Anthropic | [Constitutional AI](https://arxiv.org/abs/2212.08073) |
