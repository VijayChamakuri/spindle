from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

_SUPPORTED_TYPES = frozenset({"object", "string", "integer", "number", "boolean", "array"})
_ALLOWED_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "title",
        "description",
        "$schema",
    }
)
_ESCAPES = ('"', "\\", "/", "b", "f", "n", "r", "t")
_DIGITS = "0123456789"
_NONZERO = "123456789"


class SchemaError(ValueError):
    pass


def _is_str_char(ch: str) -> bool:
    return ord(ch) >= 0x20 and ch not in ('"', "\\")


def _enum_matches_type(value: Any, schema_type: str) -> bool:
    if schema_type == "boolean":
        return isinstance(value, bool)
    if schema_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if schema_type == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if schema_type == "string":
        return isinstance(value, str)
    return False


def validate_schema(schema: Any) -> None:
    if not isinstance(schema, dict):
        raise SchemaError("schema must be a JSON object")
    for key in schema:
        if key not in _ALLOWED_KEYWORDS:
            raise SchemaError(f"unsupported schema feature: '{key}'")
    if "additionalProperties" in schema and schema["additionalProperties"] is not False:
        raise SchemaError("unsupported schema feature: 'additionalProperties'")

    if "enum" in schema:
        values = schema["enum"]
        if not isinstance(values, list) or not values:
            raise SchemaError("'enum' must be a non-empty array")
        schema_type = schema.get("type")
        if schema_type is not None and (
            not isinstance(schema_type, str) or schema_type not in _SUPPORTED_TYPES
        ):
            raise SchemaError(f"unsupported schema feature: type {schema_type!r}")
        for value in values:
            if isinstance(value, float) and not math.isfinite(value):
                raise SchemaError("unsupported schema feature: non-finite enum value")
            if not isinstance(value, str | int | float | bool):
                raise SchemaError("unsupported schema feature: non-scalar enum value")
            if schema_type is not None and not _enum_matches_type(value, schema_type):
                raise SchemaError(f"enum value {value!r} does not match type {schema_type!r}")
        return

    schema_type = schema.get("type")
    if not isinstance(schema_type, str) or schema_type not in _SUPPORTED_TYPES:
        raise SchemaError(f"unsupported schema feature: type {schema_type!r}")

    if schema_type == "object":
        if "items" in schema:
            raise SchemaError("unsupported schema feature: 'items' on object")
        props = schema.get("properties")
        if not isinstance(props, dict):
            raise SchemaError("object schema requires 'properties'")
        required = schema.get("required")
        if required is None:
            if props:
                raise SchemaError("unsupported schema feature: optional properties")
            required = []
        if not isinstance(required, list) or not all(isinstance(k, str) for k in required):
            raise SchemaError("'required' must be an array of property names")
        if len(set(required)) != len(required):
            raise SchemaError("'required' contains duplicate property names")
        if any(k not in props for k in required):
            raise SchemaError("'required' references an unknown property")
        if set(props) != set(required):
            raise SchemaError("unsupported schema feature: optional properties")
        for sub in props.values():
            validate_schema(sub)
        return

    if schema_type == "array":
        for bad in ("properties", "required", "additionalProperties"):
            if bad in schema:
                raise SchemaError(f"unsupported schema feature: '{bad}' on array")
        items = schema.get("items")
        if isinstance(items, list):
            raise SchemaError("unsupported schema feature: tuple 'items'")
        if not isinstance(items, dict):
            raise SchemaError("array schema requires a single 'items' schema")
        validate_schema(items)
        return

    for bad in ("properties", "required", "additionalProperties", "items"):
        if bad in schema:
            raise SchemaError(f"unsupported schema feature: '{bad}' on {schema_type}")


def parse_response_format(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SchemaError("'response_format' must be an object")
    fmt_type = raw.get("type")
    if fmt_type == "text":
        return None
    if fmt_type != "json_schema":
        raise SchemaError(f"unsupported response_format type: {fmt_type!r}")
    spec = raw.get("json_schema")
    if not isinstance(spec, dict):
        raise SchemaError("'response_format.json_schema' must be an object")
    if "name" in spec and (not isinstance(spec["name"], str) or not spec["name"]):
        raise SchemaError("'response_format.json_schema.name' must be a non-empty string")
    if "strict" in spec and not isinstance(spec["strict"], bool):
        raise SchemaError("'response_format.json_schema.strict' must be a boolean")
    schema = spec.get("schema")
    validate_schema(schema)
    return schema


class _NFA:
    def __init__(self) -> None:
        self.eps: list[list[int]] = []
        self.edges: list[dict[str, list[int]]] = []
        self.any_str: list[list[int]] = []

    def state(self) -> int:
        sid = len(self.eps)
        self.eps.append([])
        self.edges.append({})
        self.any_str.append([])
        return sid

    def add_eps(self, src: int, dst: int) -> None:
        self.eps[src].append(dst)

    def add_char(self, src: int, ch: str, dst: int) -> None:
        self.edges[src].setdefault(ch, []).append(dst)

    def add_chars(self, src: int, chars: str | tuple[str, ...], dst: int) -> None:
        for ch in chars:
            self.add_char(src, ch, dst)

    def literal(self, start: int, text: str) -> int:
        cur = start
        for ch in text:
            nxt = self.state()
            self.add_char(cur, ch, nxt)
            cur = nxt
        return cur

    def opt_space(self, start: int) -> int:
        end = self.state()
        self.add_eps(start, end)
        self.add_char(start, " ", end)
        return end

    def compile(self, schema: dict[str, Any], start: int) -> int:
        if "enum" in schema:
            end = self.state()
            for val in schema["enum"]:
                branch = self.state()
                self.add_eps(start, branch)
                tail = self.literal(branch, json.dumps(val, ensure_ascii=False))
                self.add_eps(tail, end)
            return end

        kind = schema["type"]
        if kind == "boolean":
            end = self.state()
            for word in ("true", "false"):
                branch = self.state()
                self.add_eps(start, branch)
                self.add_eps(self.literal(branch, word), end)
            return end

        if kind == "integer":
            return self._integer(start)

        if kind == "number":
            int_end = self._integer(start)
            frac_end = self.state()
            self.add_eps(int_end, frac_end)
            dot = self.state()
            frac_digits = self.state()
            self.add_char(int_end, ".", dot)
            self.add_chars(dot, _DIGITS, frac_digits)
            self.add_chars(frac_digits, _DIGITS, frac_digits)
            self.add_eps(frac_digits, frac_end)

            end = self.state()
            self.add_eps(frac_end, end)
            exp_e = self.state()
            exp_sign = self.state()
            exp_d1 = self.state()
            exp_d2 = self.state()
            self.add_chars(frac_end, "eE", exp_e)
            self.add_eps(exp_e, exp_sign)
            self.add_chars(exp_e, "+-", exp_sign)
            self.add_chars(exp_sign, _DIGITS, exp_d1)
            self.add_eps(exp_d1, end)
            self.add_chars(exp_d1, _DIGITS, exp_d2)
            self.add_eps(exp_d2, end)
            return end

        if kind == "string":
            body = self.state()
            esc = self.state()
            end = self.state()
            self.add_char(start, '"', body)
            self.any_str[body].append(body)
            self.add_char(body, "\\", esc)
            self.add_chars(esc, _ESCAPES, body)
            self.add_char(body, '"', end)
            return end

        if kind == "array":
            opened = self.state()
            end = self.state()
            self.add_char(start, "[", opened)
            self.add_char(opened, "]", end)
            item_start = self.state()
            self.add_eps(opened, item_start)
            item_end = self.compile(schema["items"], item_start)
            self.add_char(item_end, "]", end)
            comma = self.state()
            self.add_char(item_end, ",", comma)
            after_comma = self.opt_space(comma)
            self.add_eps(after_comma, item_start)
            return end

        if kind == "object":
            cur = self.state()
            self.add_char(start, "{", cur)
            props = schema["properties"]
            for i, key in enumerate(schema.get("required", [])):
                if i > 0:
                    comma = self.state()
                    self.add_char(cur, ",", comma)
                    cur = self.opt_space(comma)
                cur = self.literal(cur, json.dumps(key, ensure_ascii=False) + ":")
                cur = self.opt_space(cur)
                cur = self.compile(props[key], cur)
            end = self.state()
            self.add_char(cur, "}", end)
            return end

        raise SchemaError(f"unsupported schema feature: type {kind!r}")

    def _integer(self, start: int) -> int:
        after_sign = self.state()
        self.add_eps(start, after_sign)
        self.add_char(start, "-", after_sign)
        end = self.state()
        digits = self.state()
        self.add_char(after_sign, "0", end)
        self.add_chars(after_sign, _NONZERO, digits)
        self.add_chars(digits, _DIGITS, digits)
        self.add_eps(digits, end)
        return end

    def closure(self, states: set[int]) -> frozenset[int]:
        seen = set(states)
        stack = list(states)
        while stack:
            u = stack.pop()
            for v in self.eps[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return frozenset(seen)


@dataclass(frozen=True)
class SchemaDFA:
    trans: tuple[dict[str, int], ...]
    default_next: tuple[int | None, ...]
    accepting: tuple[bool, ...]
    min_chars: tuple[int, ...]

    def step_char(self, state: int, ch: str) -> int | None:
        nxt = self.trans[state].get(ch)
        if nxt is not None:
            return nxt
        default = self.default_next[state]
        if default is not None and _is_str_char(ch):
            return default
        return None

    def advance(self, state: int, piece: str) -> int | None:
        cur: int | None = state
        for ch in piece:
            cur = self.step_char(cur, ch)
            if cur is None:
                return None
        return cur

    def is_terminal_accept(self, state: int) -> bool:
        return self.accepting[state] and not self.trans[state] and self.default_next[state] is None


def compile_schema(schema: dict[str, Any]) -> SchemaDFA:
    return compile_schemas([schema])


def compile_schemas(schemas: list[dict[str, Any]]) -> SchemaDFA:
    if not schemas:
        raise SchemaError("at least one schema is required")
    for schema in schemas:
        validate_schema(schema)
    nfa = _NFA()
    start = nfa.state()
    if len(schemas) == 1:
        accept = nfa.compile(schemas[0], start)
    else:
        accept = nfa.state()
        for schema in schemas:
            branch = nfa.state()
            nfa.add_eps(start, branch)
            nfa.add_eps(nfa.compile(schema, branch), accept)

    start_set = nfa.closure({start})
    state_ids: dict[frozenset[int], int] = {start_set: 0}
    queue: deque[frozenset[int]] = deque([start_set])
    trans: list[dict[str, int]] = []
    default_next: list[int | None] = []
    accepting: list[bool] = []

    def get_id(subset: frozenset[int]) -> int:
        sid = state_ids.get(subset)
        if sid is None:
            sid = len(state_ids)
            state_ids[subset] = sid
            queue.append(subset)
        return sid

    while queue:
        subset = queue.popleft()
        accepting.append(accept in subset)
        chars: set[str] = set()
        any_targets: set[int] = set()
        for u in subset:
            chars.update(nfa.edges[u])
            any_targets.update(nfa.any_str[u])
        if any_targets:
            default_next.append(get_id(nfa.closure(any_targets)))
        else:
            default_next.append(None)
        row: dict[str, int] = {}
        for ch in chars:
            targets: set[int] = set()
            for u in subset:
                if ch in nfa.edges[u]:
                    targets.update(nfa.edges[u][ch])
            if any_targets and _is_str_char(ch):
                targets.update(any_targets)
            row[ch] = get_id(nfa.closure(targets))
        trans.append(row)

    n = len(trans)
    rev: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in trans[u].values():
            rev[v].append(u)
        d = default_next[u]
        if d is not None:
            rev[d].append(u)
    dist = [10**9] * n
    bfs: deque[int] = deque()
    for u, acc in enumerate(accepting):
        if acc:
            dist[u] = 0
            bfs.append(u)
    while bfs:
        v = bfs.popleft()
        for u in rev[v]:
            if dist[u] > dist[v] + 1:
                dist[u] = dist[v] + 1
                bfs.append(u)

    return SchemaDFA(tuple(trans), tuple(default_next), tuple(accepting), tuple(dist))


class VocabIndex:
    def __init__(self, pieces: list[str | None], eos_ids: frozenset[int]) -> None:
        self.pieces = pieces
        self.eos_ids = sorted(eos_ids)
        self.eos_set = eos_ids
        self.by_first: dict[str, list[tuple[int, str]]] = {}
        str_safe: list[int] = []
        self.str_special: list[tuple[int, str]] = []
        for tid, piece in enumerate(pieces):
            if not piece:
                continue
            self.by_first.setdefault(piece[0], []).append((tid, piece))
            if all(_is_str_char(c) for c in piece):
                str_safe.append(tid)
            elif all(ord(c) >= 0x20 for c in piece):
                self.str_special.append((tid, piece))
        self.str_safe_ids = str_safe


class SchemaMasker:
    def __init__(self, dfa: SchemaDFA, vocab: VocabIndex, device: torch.device) -> None:
        self.dfa = dfa
        self.vocab = vocab
        self.device = device
        self._cache: dict[int, tuple[torch.Tensor, list[tuple[int, int]]]] = {}

    def allowed_for(self, state: int) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        dfa = self.dfa
        transitions: list[tuple[int, int]] = []
        if dfa.default_next[state] == state:
            for tid, piece in self.vocab.str_special:
                nxt = dfa.advance(state, piece)
                if nxt is not None:
                    transitions.append((tid, nxt))
            ids = list(self.vocab.str_safe_ids) + [tid for tid, _ in transitions]
        else:
            seen: set[int] = set()
            for ch in dfa.trans[state]:
                for tid, piece in self.vocab.by_first.get(ch, ()):
                    if tid in seen:
                        continue
                    nxt = dfa.advance(state, piece)
                    if nxt is not None:
                        seen.add(tid)
                        transitions.append((tid, nxt))
            if dfa.accepting[state]:
                for eos_id in self.vocab.eos_ids:
                    if eos_id < len(self.vocab.pieces):
                        transitions.append((eos_id, -1))
            ids = [tid for tid, _ in transitions]
        tensor = torch.tensor(ids, dtype=torch.long, device=self.device)
        entry = (tensor, transitions)
        self._cache[state] = entry
        return entry


class ConstraintState:
    def __init__(self, masker: SchemaMasker, state: int = 0, done: bool = False) -> None:
        self.masker = masker
        self.state = state
        self.done = done

    def clone(self) -> ConstraintState:
        return ConstraintState(self.masker, self.state, self.done)

    def pick_token(
        self,
        logits: torch.Tensor,
        remaining: int,
        choose: Callable[[torch.Tensor], int] = lambda x: int(x.argmax()),
    ) -> int:
        all_ids, transitions = self.masker.allowed_for(self.state)
        best = int(all_ids[choose(logits[all_ids])].item())
        if best in self.masker.vocab.eos_set:
            return best
        piece = self.masker.vocab.pieces[best]
        assert piece is not None
        nxt = self.masker.dfa.advance(self.state, piece)
        assert nxt is not None
        if self.masker.dfa.min_chars[nxt] <= remaining - 1:
            return best
        dist = self.masker.dfa.min_chars
        # Approaching max_tokens: restrict to tokens that still leave room to close the JSON.
        fit = [tid for tid, ns in transitions if ns == -1 or dist[ns] <= remaining - 1]
        if not fit:
            min_d = min(0 if ns == -1 else dist[ns] for _, ns in transitions)
            fit = [tid for tid, ns in transitions if (0 if ns == -1 else dist[ns]) == min_d]
        fit_t = torch.tensor(fit, dtype=torch.long, device=logits.device)
        return int(fit_t[choose(logits[fit_t])].item())

    def advance(self, token: int) -> bool:
        if token in self.masker.vocab.eos_set:
            self.done = True
            return True
        piece = self.masker.vocab.pieces[token]
        assert piece is not None
        nxt = self.masker.dfa.advance(self.state, piece)
        assert nxt is not None
        self.state = nxt
        self.done = self.masker.dfa.is_terminal_accept(self.state)
        return self.done


class SchemaCache:
    def __init__(self, vocab: VocabIndex, device: torch.device, max_entries: int = 64) -> None:
        self.vocab = vocab
        self.device = device
        self.max_entries = max_entries
        self._maskers: dict[str, SchemaMasker] = {}

    def state_for(self, schema: dict[str, Any]) -> ConstraintState:
        return self.state_for_any([schema])

    def state_for_any(self, schemas: list[dict[str, Any]]) -> ConstraintState:
        key = json.dumps(schemas, sort_keys=True, separators=(",", ":"))
        masker = self._maskers.get(key)
        if masker is None:
            if len(self._maskers) >= self.max_entries:
                del self._maskers[next(iter(self._maskers))]
            masker = SchemaMasker(compile_schemas(schemas), self.vocab, self.device)
            self._maskers[key] = masker
        return ConstraintState(masker)
