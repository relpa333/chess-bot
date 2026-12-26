
#!/usr/bin/env python3
"""
SQLite Tabanlı Ultra-Hızlı Kendi Kendine Eğitim Motoru (Kaggle / Gece Boyu Eğitim)
---------------------------------------------------------------------------------
JSON yerine disk tabanlı SQLite (WAL modu) kullanarak RAM şişmeden milyonlarca
pozisyonu ve açılış istatistiğini biriktirir.

Kurulum:
    pip install python-chess

Kullanım örnekleri:
    # 10 saat boyunca 4 çekirdekli gece eğitimi (Kaggle için ideal)
    python3 chess_sqlite_trainer.py --hours 10.5 --depth 1 --workers 4

    # Sabit oyun sayısıyla hızlı test
    python3 chess_sqlite_trainer.py --games 200 --depth 1 --workers 2

    # İstatistikleri gör
    python3 chess_sqlite_trainer.py --stats

    # En çok ziyaret edilen pozisyonları JSON olarak dışa aktar (lichess_bot_runner.py için)
    python3 chess_sqlite_trainer.py --export-json chess_ai_memory.json --min-visits 2
"""

import argparse
import json
import math
import os
import random
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import chess

DB_FILE = "chess_ai_memory.db"

OPENINGS: Dict[str, List[str]] = {
    "İtalyan Oyunu": ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"],
    "İspanyol Açılışı (Ruy Lopez)": ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],
    "Sicilya Savunması": ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4"],
    "Fransız Savunması": ["e2e4", "e7e6", "d2d4", "d7d5"],
    "Caro-Kann Savunması": ["e2e4", "c7c6", "d2d4", "d7d5"],
    "Vezir Gambiti": ["d2d4", "d7d5", "c2c4", "e7e6"],
    "Londra Sistemi": ["d2d4", "d7d5", "g1f3", "g8f6", "c1f4"],
    "Şah Gambiti": ["e2e4", "e7e5", "f2f4"],
    "İskandinav Savunması": ["e2e4", "d7d5", "e4d5", "d8d5"],
    "Viyana Oyunu": ["e2e4", "e7e5", "b1c3", "g8f6"],
}

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

PAWN_PST = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 27, 27, 10,  5,  5,
    0,  0,  0, 24, 24,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-20,-20, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0,
]

KNIGHT_PST = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

BISHOP_PST = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

ROOK_PST = [
    0,  0,  0,  0,  0,  0,  0,  0,
    5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    0,  0,  0,  5,  5,  0,  0,  0,
]

QUEEN_PST = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
    0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]

PST_BLACK = {
    chess.PAWN: PAWN_PST,
    chess.KNIGHT: KNIGHT_PST,
    chess.BISHOP: BISHOP_PST,
    chess.ROOK: ROOK_PST,
    chess.QUEEN: QUEEN_PST,
}
PST_WHITE = {pt: [tbl[chess.square_mirror(sq)] for sq in range(64)] for pt, tbl in PST_BLACK.items()}


def position_key(board: chess.Board) -> str:
    parts = board.fen().split(" ")
    return " ".join(parts[:3])


def evaluate_board(board: chess.Board) -> float:
    score = 0.0
    for sq, piece in board.piece_map().items():
        pt = piece.piece_type
        base = PIECE_VALUES[pt]
        if piece.color == chess.WHITE:
            pst = PST_WHITE.get(pt)
            score += base + (pst[sq] if pst is not None else 0.0)
        else:
            pst = PST_BLACK.get(pt)
            score -= base + (pst[sq] if pst is not None else 0.0)
    return score if board.turn == chess.WHITE else -score


def order_moves(board: chess.Board) -> List[chess.Move]:
    piece_at = board.piece_at
    is_cap = board.is_capture

    def score(move: chess.Move) -> int:
        s = 0
        if is_cap(move):
            captured = piece_at(move.to_square)
            attacker = piece_at(move.from_square)
            cap_val = PIECE_VALUES[captured.piece_type] if captured else 100
            att_val = PIECE_VALUES[attacker.piece_type] if attacker else 100
            s += 10 * cap_val - att_val
        if move.promotion:
            s += 800
        return s

    return sorted(board.legal_moves, key=score, reverse=True)


def negamax(board: chess.Board, depth: int, alpha: float, beta: float, tt: dict) -> float:
    if depth == 0:
        return evaluate_board(board)

    tk = (board._transposition_key(), depth)
    cached = tt.get(tk)
    if cached is not None:
        return cached

    moves = order_moves(board)
    if not moves:
        return (-100000.0 - depth) if board.is_check() else 0.0
    if board.is_insufficient_material():
        return 0.0

    best = -math.inf
    for move in moves:
        board.push(move)
        val = -negamax(board, depth - 1, -beta, -alpha, tt)
        board.pop()
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break

    if len(tt) < 40000:
        tt[tk] = best
    return best


def material_diff_white(board: chess.Board) -> int:
    total = 0
    for piece in board.piece_map().values():
        if piece.piece_type == chess.KING:
            continue
        v = PIECE_VALUES[piece.piece_type]
        total += v if piece.color == chess.WHITE else -v
    return total


def choose_opening(openings_stats: Dict[str, dict], exploration_c: float = 1.41) -> str:
    total_games = max(1, sum(s["games"] for s in openings_stats.values()))
    unplayed = [name for name, s in openings_stats.items() if s["games"] == 0]
    if unplayed:
        return random.choice(unplayed)

    best_name = None
    best_ucb = -math.inf
    for name, s in openings_stats.items():
        n = s["games"]
        win_rate = (s["white_wins"] + 0.5 * s["draws"]) / n
        ucb = win_rate + exploration_c * math.sqrt(math.log(total_games) / n)
        if ucb > best_ucb:
            best_ucb = ucb
            best_name = name
    return best_name or random.choice(list(OPENINGS.keys()))


def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=60.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS openings (
            name TEXT PRIMARY KEY,
            games INTEGER NOT NULL DEFAULT 0,
            white_wins INTEGER NOT NULL DEFAULT 0,
            black_wins INTEGER NOT NULL DEFAULT 0,
            draws INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS q_table (
            pos_key TEXT NOT NULL,
            move_uci TEXT NOT NULL,
            visits INTEGER NOT NULL DEFAULT 0,
            value_sum REAL NOT NULL DEFAULT 0.0,
            PRIMARY KEY (pos_key, move_uci)
        )
        """
    )
    for name in OPENINGS:
        conn.execute(
            "INSERT OR IGNORE INTO openings (name, games, white_wins, black_wins, draws) VALUES (?, 0, 0, 0, 0)",
            (name,),
        )
    conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('total_games', '0')")
    conn.commit()
    return conn


def get_openings_stats(conn: sqlite3.Connection) -> Dict[str, dict]:
    rows = conn.execute("SELECT name, games, white_wins, black_wins, draws FROM openings").fetchall()
    return {
        name: {"games": g, "white_wins": w, "black_wins": b, "draws": d}
        for name, g, w, b, d in rows
    }


def _worker_play_batch(args: Tuple[int, int, int, float, Dict[str, dict]]) -> dict:
    batch_games, depth, max_plies, epsilon, openings_snapshot = args
    delta_openings = {name: [0, 0, 0, 0] for name in OPENINGS}  # games, w, b, d
    delta_q: Dict[Tuple[str, str], List[float]] = {}  # (pos_key, uci) -> [visits, value_sum]

    for _ in range(batch_games):
        board = chess.Board()
        opening_name = choose_opening(openings_snapshot)
        opening_moves = OPENINGS[opening_name]
        history: List[Tuple[str, str, bool]] = []

        for uci in opening_moves:
            m = chess.Move.from_uci(uci)
            if m in board.legal_moves:
                history.append((position_key(board), uci, board.turn == chess.WHITE))
                board.push(m)

        tt: dict = {}
        while not board.is_game_over() and len(board.move_stack) < max_plies:
            pk = position_key(board)
            is_w = board.turn == chess.WHITE
            legal_moves = list(board.legal_moves)

            if random.random() < epsilon:
                best_move = random.choice(legal_moves)
            else:
                best_score = -math.inf
                best_move = legal_moves[0]
                for move in order_moves(board):
                    board.push(move)
                    s = -negamax(board, depth - 1, -math.inf, math.inf, tt)
                    board.pop()
                    s += random.uniform(-1.5, 1.5)
                    if s > best_score:
                        best_score = s
                        best_move = move

            history.append((pk, best_move.uci(), is_w))
            board.push(best_move)

        if board.is_checkmate():
            white_result = 0.0 if board.turn == chess.WHITE else 1.0
        elif board.is_game_over():
            white_result = 0.5
        else:
            wmat = material_diff_white(board)
            white_result = 1.0 if wmat >= 250 else (0.0 if wmat <= -250 else 0.5)

        op = delta_openings[opening_name]
        op[0] += 1
        openings_snapshot[opening_name]["games"] += 1
        if white_result == 1.0:
            op[1] += 1
            openings_snapshot[opening_name]["white_wins"] += 1
        elif white_result == 0.0:
            op[2] += 1
            openings_snapshot[opening_name]["black_wins"] += 1
        else:
            op[3] += 1
            openings_snapshot[opening_name]["draws"] += 1

        white_reward = (white_result - 0.5) * 2.0
        n = len(history)
        for idx, (pk, uci, is_w) in enumerate(history):
            discount = 0.99 ** max(0, n - 1 - idx)
            reward = (white_reward if is_w else -white_reward) * discount
            entry = delta_q.get((pk, uci))
            if entry is None:
                delta_q[(pk, uci)] = [1, reward]
            else:
                entry[0] += 1
                entry[1] += reward

    return {"openings": delta_openings, "q_items": delta_q, "games": batch_games}


def commit_delta(conn: sqlite3.Connection, delta: dict) -> None:
    conn.execute(
        "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT) WHERE key = 'total_games'",
        (delta["games"],),
    )
    conn.executemany(
        """
        UPDATE openings
        SET games = games + ?, white_wins = white_wins + ?, black_wins = black_wins + ?, draws = draws + ?
        WHERE name = ?
        """,
        [(g, w, b, d, name) for name, (g, w, b, d) in delta["openings"].items() if g > 0],
    )
    conn.executemany(
        """
        INSERT INTO q_table (pos_key, move_uci, visits, value_sum)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(pos_key, move_uci) DO UPDATE SET
            visits = visits + excluded.visits,
            value_sum = value_sum + excluded.value_sum
        """,
        [(pk, uci, int(v), float(s)) for (pk, uci), (v, s) in delta["q_items"].items()],
    )
    conn.commit()


def print_stats(conn: sqlite3.Connection) -> None:
    total_games = int(conn.execute("SELECT value FROM meta WHERE key = 'total_games'").fetchone()[0])
    total_entries = conn.execute("SELECT COUNT(*) FROM q_table").fetchone()[0]
    total_positions = conn.execute("SELECT COUNT(DISTINCT pos_key) FROM q_table").fetchone()[0]
    rows = conn.execute("SELECT name, games, white_wins, black_wins, draws FROM openings").fetchall()

    print("\n=== SQLITE EĞİTİM RAPORU (Beyaz Açısından) ===")
    print(f"Toplam Oyun: {total_games:,}")
    print(f"Benzersiz Pozisyon: {total_positions:,} | Pozisyon-Hamle Kaydı: {total_entries:,}")
    print(f"{'Açılış':<30} {'Oyun':>8} {'G':>6} {'B':>6} {'M':>6} {'Başarı %':>9}")
    print("-" * 70)

    scored = []
    for name, g, w, b, d in rows:
        pct = ((w + 0.5 * d) / g * 100.0) if g > 0 else 0.0
        scored.append((pct, g, name, w, d, b))

    for pct, g, name, w, d, b in sorted(scored, reverse=True):
        print(f"{name:<30} {g:>8,} {w:>6,} {d:>6,} {b:>6,} {pct:>8.1f}%")


def export_to_json(conn: sqlite3.Connection, json_path: str, min_visits: int = 2, max_positions: int = 50000) -> None:
    """En çok ziyaret edilen pozisyonları lichess_bot_runner.py uyumlu JSON'a aktarır."""
    total_games = int(conn.execute("SELECT value FROM meta WHERE key = 'total_games'").fetchone()[0])
    openings = get_openings_stats(conn)

    # En değerli / en çok ziyaret edilen kayıtları al
    rows = conn.execute(
        """
        SELECT pos_key, move_uci, visits, value_sum
        FROM q_table
        WHERE visits >= ?
        ORDER BY visits DESC
        LIMIT ?
        """,
        (min_visits, max_positions),
    ).fetchall()

    q_table: Dict[str, Dict[str, dict]] = {}
    for pk, uci, visits, val_sum in rows:
        q_table.setdefault(pk, {})[uci] = {"visits": int(visits), "value_sum": float(val_sum)}

    payload = {
        "total_games": total_games,
        "weights": {"pst_scale": 1.0, "mobility_bonus": 2.0, "learned_bias": 35.0},
        "openings": openings,
        "q_table": q_table,
        "recent_blunders": [],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    size_mb = os.path.getsize(json_path) / (1024 * 1024)
    print(f"Dışa aktarıldı: {json_path} ({len(q_table):,} pozisyon, {size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="SQLite tabanlı hızlı satranç self-play eğitici")
    parser.add_argument("--db", type=str, default=DB_FILE, help="SQLite dosya yolu")
    parser.add_argument("--games", type=int, default=0, help="Oynanacak sabit oyun sayısı (0 = --hours kullanılır)")
    parser.add_argument("--hours", type=float, default=0.0, help="Süre bazlı eğitim (ör. Kaggle için 10.5)")
    parser.add_argument("--batch-size", type=int, default=400, help="Her çekirdek grubunda/raporda oyun sayısı")
    parser.add_argument("--depth", type=int, default=1, help="Arama derinliği (1 çok hızlı, 2 daha güçlü)")
    parser.add_argument("--max-plies", type=int, default=70, help="Oyun başı maksimum yarım hamle")
    parser.add_argument("--epsilon", type=float, default=0.10, help="Keşif oranı")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2, help="Paralel CPU çekirdek sayısı")
    parser.add_argument("--stats", action="store_true", help="Sadece istatistikleri göster")
    parser.add_argument("--export-json", type=str, default="", help="Lichess bot için JSON dışa aktarım yolu")
    parser.add_argument("--min-visits", type=int, default=2, help="JSON aktarımında minimum ziyaret sayısı")
    args = parser.parse_args()

    conn = init_db(args.db)

    if args.stats:
        print_stats(conn)
        return

    if args.export_json:
        export_to_json(conn, args.export_json, min_visits=args.min_visits)
        return

    if args.games <= 0 and args.hours <= 0:
        args.games = 400

    workers = max(1, args.workers)
    t_start = time.time()
    deadline = (t_start + args.hours * 3600.0) if args.hours > 0 else None
    remaining = args.games if args.games > 0 else None
    done_this_run = 0

    mode_txt = f"{args.hours:.2f} saat" if deadline else f"{args.games:,} oyun"
    print(f"SQLite Eğitim Başlıyor | Hedef: {mode_txt} | Derinlik: {args.depth} | Çekirdek: {workers} | DB: {args.db}")
    print("-" * 74)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            if deadline is not None and time.time() >= deadline:
                break
            if remaining is not None and remaining <= 0:
                break

            batch_total = args.batch_size if remaining is None else min(args.batch_size, remaining)
            per_worker = max(1, batch_total // workers)
            rem = batch_total - per_worker * workers
            openings_snapshot = get_openings_stats(conn)

            tasks = []
            for i in range(workers):
                n_g = per_worker + (1 if i < rem else 0)
                if n_g > 0:
                    tasks.append((n_g, args.depth, args.max_plies, args.epsilon, {k: dict(v) for k, v in openings_snapshot.items()}))

            for delta in pool.map(_worker_play_batch, tasks):
                commit_delta(conn, delta)
                done_this_run += delta["games"]

            if remaining is not None:
                remaining -= batch_total

            elapsed = max(0.001, time.time() - t_start)
            db_mb = os.path.getsize(args.db) / (1024 * 1024)
            print(
                f"İlerleme: {done_this_run:,} oyun | Hız: {done_this_run/elapsed:.1f} oyun/sn | "
                f"Süre: {elapsed/60:.1f} dk | DB: {db_mb:.1f} MB",
                flush=True,
            )

    print("-" * 74)
    print(f"Eğitim tamamlandı! Bu koşuda: {done_this_run:,} oyun | Toplam süre: {(time.time()-t_start)/60:.1f} dk")
    print_stats(conn)
    conn.close()


if __name__ == "__main__":
    main()
