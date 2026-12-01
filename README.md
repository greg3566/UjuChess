# **Uju Chess**
**Uju Chess** is a turn-based strategy game where players gather minerals, produce pieces, and move them to overpower their opponent.

## **Rules**
[English](docs/rulebook_en.md)  
[Korean (한국어)](docs/rulebook_kr.md)

## **Downloads**
For Windows users, download the `UjuChess.zip` from the Assets in [Releases](https://github.com/greg3566/UjuChess/releases). Extract it and run `main.exe` (local game), `server.exe` or `client.exe` inside the extracted folder. To play against the network AI, download `auto.zip` as well, extract it and run `auto.exe` inside.

## **Running from source**
Requires Python 3.8+ (standard library only). From the repository root:

- `python -m apps.main`: local game on one screen.
- `python -m apps.server`: host an online game (TCP port 50010).
- `python -m apps.client`: join an online game. Set `serverip` in `config/config.json` to the host's address first.
- `python -m apps.auto [checkpoint]`: play as white against the network AI of the checkpoint (default `models/best.pt`, needs torch), or the heuristic AI if it is missing.

## **License**
Copyright (c) 2025-2026 greg3566, driedham

- Code: [GNU GPL v3.0](LICENSE)
- Documents in [docs/](docs/) (rulebooks, images and guides): [CC BY-NC-SA 4.0](docs/LICENSE)
