"""Schema-constrained decoding: while the model writes SQL, only allow table and column
names that exist in the question's database.

At each step the processor looks at the model's most likely next tokens in order and keeps
the first that leaves the partial SQL schema-valid. When the top token is already valid it
is kept, so outputs only differ from plain greedy decoding where the model was about to
write a name that does not exist. If none of the top tokens is valid, the step is left
unconstrained rather than forcing a poor token.

Checks on the partial SQL (case-insensitive; the last name may be incomplete, in which case
it only has to be the start of a valid name):
- a name right after FROM or JOIN must be a table (or a CTE defined earlier);
- in ``X.Y``, if X is a table or an alias already bound by FROM/JOIN, Y must be one of that
  table's columns; if X is not bound yet (aliases come after SELECT), Y must be a column of
  some table;
- any other bare name must be a column, table, alias, output alias, CTE, SQL keyword or
  function name.
"""
from __future__ import annotations



import re

import torch
from sqlglot.dialects.sqlite import SQLite
from sqlglot.tokens import Tokenizer, TokenType
from transformers import LogitsProcessor

from src.sql_repair import Schema

_TOKENIZER = SQLite.Tokenizer()  # knows `backtick` and [bracket] names
_KEYWORDS = {word.lower() for k in Tokenizer.KEYWORDS for word in k.split()} | {
    "count", "sum", "avg", "min", "max", "cast", "iif", "strftime", "substr", "substring",
    "julianday", "round", "length", "abs", "upper", "lower", "coalesce", "ifnull", "nullif",
    "replace", "instr", "date", "datetime", "time", "trim", "ltrim", "rtrim", "real", "integer",
    "text", "float", "group_concat", "total", "random", "printf", "rank", "dense_rank",
    "row_number", "over", "partition", "glob", "like", "escape", "true", "false", "unicode",
    "hex", "quote", "typeof", "sign", "ceil", "floor", "power", "sqrt", "mod", "exp", "ln",
}
_NAME_TYPES = {TokenType.VAR, TokenType.IDENTIFIER}
# Aliases are usually used (SELECT T1.x) before FROM defines them, so an unfinished bare word
# that looks like an alias is allowed until the following "." and FROM clause settle it.
_ALIAS_LIKE = re.compile(r"[a-z]{1,2}[0-9]{0,2}")


class SchemaChecker:
    def __init__(self, schema: Schema):
        self.schema = schema
        self.tables = {t.lower(): t for t in schema.columns}
        self.columns = {c.lower() for cols in schema.columns.values() for c in cols}
        self.table_columns = {t.lower(): {c.lower() for c in cols} for t, cols in schema.columns.items()}

    @staticmethod
    def _starts(prefix: str, names) -> bool:
        return any(name.startswith(prefix) for name in names)

    def valid(self, sql: str) -> bool:
        """True if every name in the partial SQL is schema-valid."""
        return self._violation(sql)[0] is None

    def allows(self, sql: str) -> bool:
        """True unless the name currently being written (the last one) is invalid.

        Earlier names are not re-judged: when FROM later binds an alias that makes an earlier
        column reference invalid, the damage is already done, and blocking the tokens that
        follow would only push the model into a different, usually worse, query.
        """
        index, last_name = self._violation(sql)
        return index is None or index != last_name

    def _violation(self, sql: str):
        """Return (index of the first invalid name token or None, index of the last name token)."""
        sql = sql.lstrip()
        if "\n" in sql:
            return None, None  # only the first line is kept
        partial = bool(sql) and (sql[-1].isalnum() or sql[-1] == "_")
        open_quote = sql.count("`") % 2 == 1
        text = sql
        if sql.count("'") % 2 == 1:
            text = sql[:sql.rfind("'")]  # inside a string literal: judge what came before it
            partial = False
        tail = None
        if open_quote:
            cut = text.rfind("`")
            tail, text = text[cut + 1:].lower(), text[:cut]
            partial = False
        try:
            tokens = _TOKENIZER.tokenize(text)
        except Exception:
            return None, None  # cannot judge; do not interfere
        if open_quote:
            tokens.append(None)  # stands for the unfinished quoted name
        return self._check(tokens, partial, tail)

    def _check(self, tokens, partial: bool, tail: str | None):
        # alias -> tables it is bound to (None: derived table or CTE). Subqueries may reuse an
        # alias for another table, so a column may belong to any of them.
        aliases: dict[str, set] = {}
        output_aliases: set[str] = set()
        ctes: set[str] = set()
        last = len(tokens) - 1

        def complete(index: int) -> bool:
            return index < last or not partial

        def bind(alias: str, table) -> None:
            aliases.setdefault(alias, set()).add(table)

        # First pass: bindings anywhere in the partial SQL (FROM may come before or after use).
        for i, tok in enumerate(tokens):
            if tok is None:
                continue
            prev = tokens[i - 1] if i else None
            if prev is not None and prev.token_type in (TokenType.FROM, TokenType.JOIN) and                     tok.token_type in _NAME_TYPES and complete(i):
                table = tok.text.lower()
                table = table if table in self.tables else None
                j = i + 1
                if j <= last and tokens[j] is not None and tokens[j].token_type == TokenType.ALIAS:
                    j += 1
                if j <= last and tokens[j] is not None and tokens[j].token_type in _NAME_TYPES                         and complete(j):
                    bind(tokens[j].text.lower(), table)
                if table:
                    bind(table, table)
            if prev is not None and tok.token_type in _NAME_TYPES and complete(i):
                if prev.token_type == TokenType.ALIAS:
                    before = tokens[i - 2] if i >= 2 else None
                    if before is not None and before.token_type == TokenType.R_PAREN:
                        bind(tok.text.lower(), None)  # derived table
                    output_aliases.add(tok.text.lower())
                elif prev.token_type == TokenType.R_PAREN:
                    bind(tok.text.lower(), None)  # derived table without AS
                elif prev.token_type == TokenType.WITH:
                    ctes.add(tok.text.lower())
            if tok.token_type in _NAME_TYPES and i + 2 <= last and tokens[i + 1] is not None                     and tokens[i + 1].token_type == TokenType.ALIAS and tokens[i + 2] is not None                     and tokens[i + 2].token_type == TokenType.L_PAREN:
                ctes.add(tok.text.lower())
        known_names = set(self.tables) | self.columns | set(aliases) | output_aliases | ctes

        names = [i for i, t in enumerate(tokens) if t is None or t.token_type in _NAME_TYPES]
        last_name = names[-1] if names else None

        for i, tok in enumerate(tokens):
            if tok is None:
                name, is_partial = tail, True
            elif tok.token_type in _NAME_TYPES:
                name, is_partial = tok.text.lower(), partial and i == last
            else:
                continue
            prev = tokens[i - 1] if i else None
            nxt = tokens[i + 1] if i < last else None
            if nxt is not None and nxt.token_type == TokenType.L_PAREN:
                continue  # function call
            if nxt is not None and nxt.token_type == TokenType.DOT:
                continue  # qualifier; checked with its column below
            if prev is not None and prev.token_type in (TokenType.ALIAS, TokenType.R_PAREN, TokenType.WITH):
                continue  # defines an alias, derived table or CTE
            if prev is not None and prev.token_type in (TokenType.FROM, TokenType.JOIN):
                pool = set(self.tables) | ctes
                if not (self._starts(name, pool) if is_partial else name in pool):
                    return i, last_name
                continue
            before = tokens[i - 2] if i >= 2 else None
            if prev is not None and prev.token_type == TokenType.DOT and before is not None \
                    and before.token_type in _NAME_TYPES:
                qualifier = before.text.lower()
                if qualifier in aliases:
                    if None in aliases[qualifier]:
                        continue  # derived table or CTE: columns unknown
                    pool = set().union(*(self.table_columns[t] for t in aliases[qualifier]))
                elif qualifier in self.tables:
                    pool = self.table_columns[qualifier]
                else:
                    pool = self.columns  # alias not bound yet
                if not (self._starts(name, pool) if is_partial else name in pool):
                    return i, last_name
                continue
            # Bare name (or the qualifier itself when it is the last, unfinished word).
            if is_partial:
                if not (self._starts(name, known_names) or self._starts(name, _KEYWORDS)
                        or _ALIAS_LIKE.fullmatch(name)):
                    return i, last_name
            elif name not in known_names and name not in _KEYWORDS:
                return i, last_name
        return None, last_name


class SchemaConstraintProcessor(LogitsProcessor):
    """Per-row schema constraint for a batch of left-padded prompts."""

    def __init__(self, tokenizer, checkers: list[SchemaChecker], prompt_width: int,
                 top_k: int = 8, num_return_sequences: int = 1):
        self.tokenizer = tokenizer
        self.checkers = checkers
        self.prompt_width = prompt_width
        self.top_k = top_k
        self.repeat = num_return_sequences
        self.interventions = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated = input_ids[:, self.prompt_width:]
        for row in range(scores.shape[0]):
            checker = self.checkers[row // self.repeat]
            ids = generated[row].tolist()
            if self.tokenizer.eos_token_id in ids or self.tokenizer.pad_token_id in ids:
                continue  # this answer is finished; later tokens are padding
            prefix = self.tokenizer.decode(ids, skip_special_tokens=True)
            if "\n" in prefix.strip():
                continue
            candidates = torch.topk(scores[row], self.top_k).indices.tolist()
            keep = None
            for rank, token in enumerate(candidates):
                if token == self.tokenizer.eos_token_id:
                    keep = token
                    break
                text = self.tokenizer.decode(ids + [token], skip_special_tokens=True)
                if checker.allows(text):
                    keep = token
                    break
            if keep is None or keep == candidates[0]:
                continue
            self.interventions += 1
            banned = [t for t in candidates[:candidates.index(keep)]]
            scores[row, banned] = float("-inf")
        return scores


