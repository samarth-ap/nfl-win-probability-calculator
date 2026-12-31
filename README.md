<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/header-still.png">
    <img src="docs/header.gif" width="100%" alt="Pixel-art football player running down the field while a chart above tracks the Bills' chance of winning. It sinks close to zero, then shoots up to 100% as the player reaches the end zone.">
  </picture>
</p>

This looks at any moment in an NFL game and guesses how likely the team with the ball is to win.

It's written in Python with pandas and scikit-learn, and trained on every play from 2016 to 2023.

## What it looks like

![Line chart of the Bills' chance of winning against the Ravens. It falls to 3% in the 4th quarter, then jumps to 100% at the end.](docs/comeback.png)

This is Ravens at Bills from Week 1 of 2025. The Bills were down 15 with 8:37 left and the model gave them a 3% chance. They won 41-40. The model never saw this game while it was training.

## How well it works

I tested it on the 2024 and 2025 seasons, which I kept out of the training data. It picks the right winner on 78% of plays, and that includes the 1st quarter, when most games could still go either way.

I also wanted to know if I could trust the percentages. When it says 70%, does that team really win 70% of the time?

| Model says | Teams actually won |
|---|---|
| 10% | 10% |
| 30% | 29% |
| 50% | 49% |
| 70% | 70% |
| 90% | 91% |

## How it works

It's a logistic regression. For every play it looks at the score, the time left, the down and distance, where the ball is, how many timeouts each team has, and the point spread from before the game.

The first version had a weird problem: it ignored the clock. It gave a team up 7 about an 84% chance whether there were 50 minutes left or 2. Less time is good if you're winning and bad if you're losing, so the two canceled out and the model decided time didn't matter.

I fixed it by adding the score divided by the square root of the time left, so the same lead counts for more late in the game. After that, a 7-point lead came out to 79% early and 96% late.

The biggest improvement came from the point spread. Before that, the model had no idea which team was better.

| Version | Right winner | Brier score (lower is better) |
|---|---|---|
| Score, time, down, distance, field position | 73.8% | 0.168 |
| + score and time combined | 73.8% | 0.166 |
| + point spread and timeouts | 78.0% | 0.149 |

## Try it

You can [read the notebook here](win_probability.ipynb) with the results already in it.

To run it yourself, download the data (about 210 MB) and start Jupyter:

```bash
pip install -r requirements.txt
curl -L --create-dirs -o "data/play_by_play_#1.parquet" "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_[2016-2025].parquet"
jupyter notebook win_probability.ipynb
```

The play-by-play data is from [nflverse](https://github.com/nflverse/nflverse-data).

## Still working on

- 4th downs. I want to use this to figure out when a team should go for it, punt or kick a field goal.
- Last-second kicks. The Bills had a 32-yard field goal to win that game with 3 seconds left, and the model only gave them 6%. It doesn't know that a kick that short usually goes in.
- Overtime. It only covers the first four quarters right now, and I left out games that ended in a tie.
