# **Uju Chess**
**Uju Chess** is a turn-based strategy game where players gather minerals, produce pieces, and move them to overpower their opponent.

## **Setup**
Place the asteroids, each player's King, and their Pawns on the designated tiles of the 7x7 board. Each player starts with 2 minerals.

![Initial setup. Numbers with ◆ mark mineral tiles.](setup.png)

## **Gameplay**
- Players take turns, activating **one or more** pieces to perform actions.
- Each piece can act **at most once per turn**.
- The number of pieces a player can activate in a single turn is limited to their total **Action Points (AP)**:
  - The King grants +2 AP, and Generals grant +1 AP.
  - On the **first turn** of the **first player**, their AP is reduced by 1.
  - Produced or promoted pieces do **not** grant AP on the same turn.

## **Actions**
Pieces can perform **one** of the following actions:
1. **Reposition**
   - A piece moves to an **empty** tile within its reposition range.
   - Reposition range:
     - Bishop, Knight, Rook, and Queen: as in standard chess.
     - Pawn: 1 tile forward or horizontally.
     - Sergeant: 1 tile horizontally or vertically; or 1 tile diagonally forward.
     - King and General: 1 tile horizontally or vertically.

2. **Attack**
   - A piece **eliminates** a target (an asteroid or an opponent's piece) within its attack range and **moves** to that tile.
   - When attacking an **opponent's** piece, **no** other pieces can act before or after it during that turn.
   - If a **Pawn** attacks an **opponent's** piece, the attacking Pawn promotes to a Sergeant.
   - Attack range:
     - Bishop, Knight, Rook, and Queen: as in standard chess.
     - Pawn: 1 tile diagonally forward (as in standard chess, excluding en passant).
     - Sergeant: 1 tile horizontally or vertically; or 1 tile diagonally forward.
     - King and General: 1 tile to the left or right.

3. **Produce**
   - Only the King and Generals can Produce.
   - Spend the player's minerals to add a new piece on an adjacent empty tile (behind, left, or right).
   - Produced pieces **cannot** act or grant AP on the same turn.
   - Producible pieces and costs:
     - King: Pawn (2), Bishop (3), Knight (3), Rook (5).
     - General: Pawn (2), Bishop (3), Knight (3), Rook (5), Queen (9).

4. **Promote**
   - Only Pawns and Sergeants can Promote.
   - Spend 4 minerals to become a General.
   - Promoted pieces **cannot** act again or grant AP on the same turn.

5. **Harvest**
   - Only Pawns on mineral tiles can Harvest.
   - At the end of the turn, the player gains minerals equal to the number on the mineral tile.

## **Game End**
- A player who **cannot** activate any pieces during their turn **loses** the game.
  - This typically happens when all pieces granting AP are eliminated.
- If the game is still undecided, it ends in a **draw** when:
  - No actions other than Reposition occur for 16 consecutive turns (8 turns per player).
  - The same position (pieces, player to move and minerals) occurs for the third time at the start of a turn.

## **FAQ**
- **Q:** How do you decide which pieces to activate and in what order?  
  **A:** Players are free to choose as long as the number of activations follows the rules.

- **Q:** Can I activate fewer pieces than my total AP?  
  **A:** Yes, but you must activate at least one piece during your turn.

- **Q:** Can Pawns capture *en passant* or *promote* to Queens?  
  **A:** No.

- **Q:** Do I lose the game if my King is eliminated?  
  **A:** No, as long as you have other pieces granting AP so you can activate a piece.

- **Q:** Can a piece attack an opponent's piece before or after activating another piece in the same turn?  
  **A:** No. When attacking an opponent's piece, no other pieces can act during that turn.

- **Q:** Can a piece attack an asteroid before or after activating another piece in the same turn?  
  **A:** Yes. That restriction applies only when you attack an opponent's piece.

- **Q:** Does Harvest require an action?  
  **A:** Yes. Harvest is one of the actions. At the end of the turn, gain minerals only for the Pawns that Harvested this turn.

- **Q:** Can I use minerals harvested this turn to produce pieces?  
  **A:** No. Harvested minerals are gained at the end of the turn, so they can be used from the next turn.

- **Q:** Can I produce multiple pieces in a single turn?  
  **A:** Yes, but each production requires an action. Thus, each piece can produce only one piece per turn.
