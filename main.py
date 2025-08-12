"""
USI準拠の将棋エンジン（VLMに構造化出力で指し手を問い合わせ）
 - 入出力: USI (stdin/stdout)
 - 局面: cshogi
 - 盤面画像: cshogi -> SVG（フォント名置換）-> CairoSVG -> PNG
 - VLM: Responses API（日本語プロンプト）+ Pydantic（responses.parse / output_parsed）
 - アーティファクト保存: PNGとプロンプト/試行ログ
"""

import os
import sys
import glob
import time
import json
import base64
import random
import textwrap
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

try:
    import cshogi
except Exception:
    print("info string Failed to import 'cshogi'. Install with: pip install cshogi", flush=True)
    raise

try:
    import cairosvg
    HAS_CAIRO = True
except Exception:
    HAS_CAIRO = False

try:
    from openai import OpenAI  # pip install openai
except Exception:
    OpenAI = None

try:
    from pydantic import BaseModel, Field, ConfigDict
except Exception:
    print("info string Failed to import 'pydantic'. Install with: pip install pydantic", flush=True)
    raise


@dataclass
class VLMConfig:
    name: str = "gpt-5"
    max_tokens: int = 1024
    save_artifacts: bool = True
    artifacts_dir: str = "artifacts"
    keep_last: int = 200
    max_retries: int = 2
    retry_backoff_sec: float = 0.0
    svg_font_name: str = "IPAMincho"
    debug_info: bool = True


class ShogiMoveReasoned(BaseModel):
    reasoning: str = Field(..., description="思考内容（日本語）")
    move: str = Field(..., description="USI形式の合法手（与えられたリストのいずれか）")


class VLMClient:
    def __init__(self, cfg: VLMConfig):
        self.cfg = cfg
        self.client = OpenAI() if OpenAI else None
        self._lock = threading.Lock()

    @staticmethod
    def _bytes_to_data_url(png_bytes: Optional[bytes]) -> Optional[str]:
        if not png_bytes:
            return None
        b64 = base64.b64encode(png_bytes).decode("ascii")
        return f"data:image/png;base64,{b64}"

    @staticmethod
    def _build_prompts_ja(sfen: str, legal_moves: List[str]) -> Tuple[str, str]:
        sys_prompt = (
            "あなたはUSI対応の将棋アシスタントです。次の局面（SFEN）と合法手リストから、"
            "手番側として最善と思う1手を1つだけ選びます。\n"
            "出力は必ず以下のJSONオブジェクトのみ："
            '{"reasoning":"日本語の根拠","move":"USIの1手（合法手のいずれか）"}'
        )
        turn_str = "先手" if cshogi.Board(sfen).turn == cshogi.BLACK else "後手"
        user_text = (
            # "局面（SFEN）:\n"
            # f"{sfen}\n\n"
            f"手番: {turn_str}\n\n"
            "合法手（この中から1つだけ選ぶ）:\n"
            + ", ".join(legal_moves) +
            "\n\n"
            "要件:\n"
            "1) フィールドは reasoning（日本語） と move（USI）\n"
            "2) reasoning は可能な限り詳しい読みを考えながら日本語で記述\n"
            "3) move は上記リストのいずれか\n"
        )
        return sys_prompt, user_text

    def _attempt_once(
        self,
        image_png_bytes: Optional[bytes],
        sfen: str,
        legal_moves: List[str],
        extra_system_note: Optional[str],
        prev_output_json: Optional[str],
        attempt_idx: int,
    ) -> tuple[bool, ShogiMoveReasoned | None, str]:
        if not self.client:
            return None, "", "OpenAI client unavailable.", None

        sys_prompt, user_text = self._build_prompts_ja(sfen, legal_moves)
        if extra_system_note:
            sys_prompt += "\n重要: 前回の出力は不正でした。理由: " + extra_system_note

        content_items = []
        data_url = self._bytes_to_data_url(image_png_bytes)
        if data_url:
            content_items.append(
                {"type": "input_text", "text": "局面は以下の画像の通りです。"})
            content_items.append(
                {"type": "input_image", "image_url": data_url})
        else:
            print(
                f"info string [DEBUG] Attempt #{attempt_idx} - No image provided", flush=True)
            raise ValueError("Image bytes are required for this attempt.")
        content_items.append({"type": "input_text", "text": user_text})
        if prev_output_json:
            content_items.append(
                {"type": "input_text", "text": "前回の不正出力(JSON):\n" + prev_output_json})

        try:
            with self._lock:
                resp = self.client.responses.parse(
                    model=self.cfg.name,
                    input=[
                        {"role": "system", "content": [
                            {"type": "input_text", "text": sys_prompt}]},
                        {"role": "user",   "content": content_items},
                    ],
                    text_format=ShogiMoveReasoned,
                    max_output_tokens=self.cfg.max_tokens,
                )

            parsed = resp.output_parsed
            mv = parsed.move.strip()
            if mv in legal_moves:
                return True, parsed, ""

            return False, None, f"Invalid move '{mv}' in response. Expected one of: {legal_moves}"

        except Exception as e:
            return False, None, e.message

    def suggest_move_with_retries(
        self, image_png_bytes: Optional[bytes], sfen: str, legal_moves: List[str]
    ) -> Tuple[Optional[str], str]:
        attempt_logs = []
        extra_system_note = None
        prev_output_json = None

        for attempt in range(self.cfg.max_retries + 1):
            suc, result, error_message = self._attempt_once(
                image_png_bytes, sfen, legal_moves,
                extra_system_note=extra_system_note,
                prev_output_json=prev_output_json,
                attempt_idx=attempt+1,
            )
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            attempt_logs.append(f"[{ts}] attempt #{attempt+1}")
            if suc:
                assert result is not None, "Expected a valid result on success"
                attempt_logs.append(f"move: {result.move}")
                attempt_logs.append(f"reasoning: {result.reasoning}")
                for line in result.reasoning.splitlines():
                    print(
                        f"info string [REASONING] {line.rstrip()}", flush=True)
            else:
                attempt_logs.append(f"error: {error_message}")

            if suc:
                return result.move.strip(), "\n".join(attempt_logs)

            extra_system_note = error_message
            if self.cfg.retry_backoff_sec > 0:
                try:
                    time.sleep(self.cfg.retry_backoff_sec)
                except Exception:
                    pass

        return None, "\n".join(attempt_logs)

    def build_prompt_text_for_save(self, image_png_bytes: Optional[bytes], sfen: str, legal_moves: List[str],
                                   attempt_log: str) -> str:
        sys_prompt, user_text = self._build_prompts_ja(sfen, legal_moves)
        schema_str = json.dumps(
            ShogiMoveReasoned.model_json_schema(), ensure_ascii=False, indent=2)
        return textwrap.dedent(f"""
            === SYSTEM (JA) ===
            {sys_prompt}

            === USER (JA) ===
            {user_text}

            === RESPONSE SCHEMA (Pydantic) ===
            {schema_str}

            === ATTEMPTS ===
            {attempt_log}
        """)


def render_board_png_bytes(board_obj: 'cshogi.Board', cfg: VLMConfig) -> Optional[bytes]:
    try:
        svg_str = board_obj.to_svg()
    except Exception as e:
        print(f"info string Board.to_svg failed: {e}", flush=True)
        return None

    target = cfg.svg_font_name
    svg_str = svg_str.replace('font-family="serif"', f'font-family="{target}"')
    svg_str = svg_str.replace(
        'font-family="sans-serif"', f'font-family="{target}"')
    svg_str = svg_str.replace("serif", target).replace("sans-serif", target)

    if not HAS_CAIRO:
        print("info string CairoSVG not available", flush=True)
        return None

    try:
        png_bytes = cairosvg.svg2png(
            bytestring=svg_str.encode("utf-8"), write_to=None)
        return png_bytes
    except Exception as e:
        print(f"info string CairoSVG render failed: {e}", flush=True)
        return None


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_bytes(path: str, data: bytes):
    with open(path, "wb") as f:
        f.write(data)


def save_text(path: str, text: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def rotate_artifacts(dirpath: str, keep_last: int):
    if keep_last <= 0:
        return
    pngs = sorted(glob.glob(os.path.join(dirpath, "*.png")))
    txts = sorted(glob.glob(os.path.join(dirpath, "*.txt")))
    excess = max(0, len(pngs) - keep_last)
    for i in range(excess):
        try:
            os.remove(pngs[i])
        except Exception:
            pass
    excess_txt = max(0, len(txts) - keep_last)
    for i in range(excess_txt):
        try:
            os.remove(txts[i])
        except Exception:
            pass


class VLMShogiEngine:
    def __init__(self, vlm: VLMClient, use_board_image: bool = True):
        self.vlm = vlm
        self.board = cshogi.Board()
        self.use_board_image = use_board_image
        self.engine_name = "VLM-Shogi (structured via responses.parse)"
        self.engine_author = "YourName"

        if self.vlm.cfg.save_artifacts:
            ensure_dir(self.vlm.cfg.artifacts_dir)

    def cmd_usi(self):
        print(f"id name {self.engine_name}")
        print(f"id author {self.engine_author}")
        print("usiok", flush=True)

    def cmd_isready(self):
        print("readyok", flush=True)

    def cmd_usinewgame(self):
        self.board = cshogi.Board()

    def cmd_setoption(self, name: str, value: str):
        pass

    def cmd_position(self, args: List[str]):
        if not args:
            return
        idx = 0
        if args[0] == "startpos":
            self.board = cshogi.Board()
            idx = 1
        elif args[0] == "sfen":
            if len(args) < 5:
                return
            sfen = " ".join(args[1:5])
            self.board = cshogi.Board()
            try:
                self.board.set_sfen(sfen)
            except Exception:
                try:
                    self.board = cshogi.Board(sfen)
                except Exception as e:
                    print(
                        f"info string cshogi failed to set sfen: {e}", flush=True)
                    return
            idx = 5
        else:
            return

        if idx < len(args) and args[idx] == "moves":
            for mv in args[idx + 1:]:
                try:
                    self.board.push_usi(mv)
                except Exception as e:
                    print(
                        f"info string Failed to push move {mv}: {e}", flush=True)
                    break

    def _get_board_image_bytes(self) -> Optional[bytes]:
        if not self.use_board_image:
            return None
        return render_board_png_bytes(self.board, self.vlm.cfg)

    def _artifact_paths(self) -> Tuple[str, str]:
        ts = int(time.time() * 1000)
        ply = self.board.move_number
        stem = os.path.join(self.vlm.cfg.artifacts_dir, f"{ts}_ply{ply}")
        return stem + ".png", stem + ".txt"

    def _save_artifacts_if_needed(self, img_bytes: Optional[bytes], prompt_text: str):
        if not self.vlm.cfg.save_artifacts:
            return
        ensure_dir(self.vlm.cfg.artifacts_dir)
        png_path, txt_path = self._artifact_paths()
        try:
            if img_bytes:
                save_bytes(png_path, img_bytes)
            save_text(txt_path, prompt_text)
        except Exception as e:
            print(f"info string Failed to save artifacts: {e}", flush=True)
        try:
            rotate_artifacts(self.vlm.cfg.artifacts_dir,
                             self.vlm.cfg.keep_last)
        except Exception:
            pass

    def _choose_move(self) -> str:
        legal_ints = list(self.board.legal_moves)
        legal = [cshogi.move_to_usi(mv) for mv in legal_ints]
        if not legal:
            return "resign"

        img_bytes = self._get_board_image_bytes()

        move, attempt_log = self.vlm.suggest_move_with_retries(
            img_bytes, self.board.sfen(), legal)

        prompt_text_for_save = self.vlm.build_prompt_text_for_save(
            img_bytes, self.board.sfen(), legal, attempt_log)
        self._save_artifacts_if_needed(img_bytes, prompt_text_for_save)

        if move not in legal:
            move = random.choice(legal)  # フォールバック
        return move

    def cmd_go(self, args: List[str]):
        if self.board.is_game_over():
            print("bestmove resign", flush=True)
            return
        mv = self._choose_move()
        if mv != "resign":
            try:
                self.board.push_usi(mv)
            except Exception as e:
                print(
                    f"info string Internal push failed for {mv}: {e}", flush=True)
                mv = "resign"
        print(f"bestmove {mv}", flush=True)

    def loop(self):
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue

            if line == 'usi':
                self.cmd_usi()
                continue
            if line == 'isready':
                self.cmd_isready()
                continue
            if line == 'usinewgame':
                self.cmd_usinewgame()
                continue
            if line.startswith('setoption'):
                continue
            if line.startswith('position'):
                self.cmd_position(line.split()[1:])
                continue
            if line.startswith('go'):
                self.cmd_go(line.split()[1:])
                continue
            if line == 'stop':
                print("bestmove 0000", flush=True)
                continue
            if line == 'quit':
                break


def main():
    cfg = VLMConfig(
        # name="gpt-5-nano",
        # name="gpt-4.1-nano",
        name="gpt-5",
        max_tokens=10000,
        save_artifacts=True,
        artifacts_dir="artifacts",
        keep_last=10,
        max_retries=2,
        retry_backoff_sec=0.0,
        svg_font_name="IPAMincho",
        debug_info=True,
    )
    vlm = VLMClient(cfg)
    engine = VLMShogiEngine(vlm, use_board_image=True)
    engine.loop()


if __name__ == '__main__':
    main()
