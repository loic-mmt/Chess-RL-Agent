# Must know of the project

`board_push` doesn't verify is the moove is authorized, use `board.push_san()` instead.

### Board :
```txt

   8 r n b q k b n r
   7 p p p p p p p p
   6 . . . . . . . .
   5 . . . . . . . .
   4 . . . . . . . .
   3 . . . . . . . .
   2 P P P P P P P P
   1 R N B Q K B N R
     a b c d e f g h
```

Maj (white)	| Min (black) |	Piece
--|--|--|
P |	p |	Pawn
N |	n |	Knight
B |	b |	Bishop
R |	r |	Rook
Q |	q |	Queen
K |	k |	King

----

### Important chess functions 
Fonction	| Use
--|--|
board.turn|	Which player's turn
board.legal_moves|	All legal_moves
board.is_legal(move)|	Verify a move
board.push(move)|	Make a move
board.pop()|	Reverse last move
board.reset()|	Reset game
board.is_capture(move)|	Verify if move take a piece
board.piece_at(square)|	Take the piece on a square
board.is_check()|	Verify if king is check
board.is_checkmate()|	Verify if king is checkmate
board.is_game_over()|	Verify if game over
board.result()|	Get game results
board.copy()|	Copy game state
board.fen()|	Text state representation


### Get state of the board

We need to use matrixes for the NN to understand the board, but we canot use a single 8x8 matrix since this would articialy give an order between pieces :

```txt
   8 -4 -2 -3 -5 -6 -3 -2 -4
   7 -1 -1 -1 -1 -1 -1 -1 -1
   6  0  0  0  0  0  0  0  0
   5  0  0  0  0  0  0  0  0
   4  0  0  0  0  0  0  0  0
   3  0  0  0  0  0  0  0  0
   2  1  1  1  1  1  1  1  1
   1  4  2  3  5  6  3  2  4
      a  b  c  d  e  f  g  h
```

So instead we will une One-Hot encoding, one matrix for each type of piece : black pawn, white queen, white pawn...

```txt
Only black pawns

   8  0  0  0  0  0  0  0  0
   7  1  1  1  1  1  1  1  1
   6  0  0  0  0  0  0  0  0
   5  0  0  0  0  0  0  0  0
   4  0  0  0  0  0  0  0  0
   3  0  0  0  0  0  0  0  0
   2  0  0  0  0  0  0  0  0
   1  0  0  0  0  0  0  0  0
      a  b  c  d  e  f  g  h

Only black queen

   8  0  0  1  0  0  0  0  0
   7  0  0  0  0  0  0  0  0
   6  0  0  0  0  0  0  0  0
   5  0  0  0  0  0  0  0  0
   4  0  0  0  0  0  0  0  0
   3  0  0  0  0  0  0  0  0
   2  0  0  0  0  0  0  0  0
   1  0  0  0  0  0  0  0  0
      a  b  c  d  e  f  g  h

and so on...
```

This way we get 12 matrix that we will stack on each other like an RDG image that has the red, green and blue chanels, we juste have 12 chanels here. We get a (12, 8, 8 )matrix.

### Steps encoding
We need to encode the moves for our cnn to be able to read them, for now they are objects : `Move.from_uci("e2e4")`.

Since the allowed moves depends on the state and the neurons need to be fixed, we need to encode each of the possible moves :
> 64 starting cases to 63 arriving cases : 64*63 = 4032
We also need to account for the PAWN promotions:
88 possible promotions per color : 
> 4032 + 176 = 4028

Once we've encoded all of our moves, we need to apply a mask on it. Our model will have 4208 possible moves, but only a few will be legal.