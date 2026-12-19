"""PreToolUse hook: guard risky Bash and PowerShell commands.

Python 3.8, stdlib only. Decisions come from a parsed shell structure, not raw substrings:

- data positions are inert: commit/PR messages, echo/printf args, search patterns, heredoc bodies fed to
  cat/git/gh (an unquoted heredoc still has its $(...) and `...` checked, because the shell runs them);
- protected files are denied only in write positions: redirect targets, rm/mv/cp/tee/sed -i/... operands,
  git checkout/restore/rm/mv paths, inline interpreter code that writes them;
- live trading, force push and hook bypass are judged on parsed argv (git global options skipped);
- anything ambiguous (unparseable quoting, variable or wildcard paths that could reach a protected file,
  pipes into destructive commands) gets `ask`, never a blind `deny`.
"""
import codecs
import fnmatch
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402

MAX_FILE_BYTES = 1024 * 1024
MAX_DEPTH = 4

# ---- live trading ------------------------------------------------------------------------------
LIVE_DOMAIN = "openapi.koreainvestment.com"
LIVE_VALUE_RE = re.compile(r"TRADING_MODE\s*=\s*[\"']?live\b", re.I)
LIVE_PS_RE = re.compile(r"\$\{?env:TRADING_MODE\}?\s*=\s*[\"']?live\b", re.I)
PS_ENV_TM_RE = re.compile(r"^(?:-\w+:)?env:[\\/]?trading_mode$", re.I)
HOOKSPATH_ENV_RE = re.compile(r"^GIT_CONFIG_(?:PARAMETERS|KEY_\d+)=.*core\.hookspath", re.I)
LIVE_NET_RE = re.compile(r"SetEnvironmentVariable\s*\(\s*[\"']TRADING_MODE[\"']\s*,\s*[\"']live", re.I)
LIVE_CODE_RE = re.compile(r"[\"']TRADING_MODE[\"']\s*(?:\]\s*=|,|:)\s*[\"']live", re.I)

# ---- protected paths (kept in sync with _common.DENY_EXACT / DENY_PREFIX) -----------------------
PROT_RELS = tuple(_common.DENY_EXACT)
PROT_DIRS = tuple(p.rstrip("/") for p in _common.DENY_PREFIX)
KILL_REL = "config/kill_switch"


def _seg_re(items):
    return re.compile(r"(?<![\w.-])(?:%s)(?![\w.-])" % "|".join(re.escape(x) for x in items))


PROT_SEG_RE = _seg_re(PROT_RELS + PROT_DIRS)
KILL_RE = _seg_re((KILL_REL,))
MENTION_RE = re.compile(r"(?<![\w-])(?:config|\.claude|kill_switch|claude~\d)(?![\w-])", re.I)
VAR_RE = re.compile(r"\$\([^)]*\)|`[^`]*`|\$(?:env:)?\{?[A-Za-z_]\w*\}?|%[A-Za-z_]\w*%")
GLOB_CHARS = "*?["
NULL_TARGETS = {"/dev/null", "nul", "$null", "/dev/stdout", "/dev/stderr", "-", "con", ""}

# ---- shell vocabulary ---------------------------------------------------------------------------
OPS = ("&&", "||", ";;", "|&", "&>>", "&>", ">>", ">|", ">&", "<&", "<<<", "<<-", "<<", "<>",
       "*>>", "*>", ";", "&", "|", "(", ")", "<", ">")
SEP_OPS = {"&&", "||", ";;", "|&", ";", "&", "|", "(", ")", "\n"}
WRITE_REDIRS = {">", ">>", ">|", "&>", "&>>", "<>", "*>", "*>>", ">&"}
KEYWORDS = {"{", "}", "!", "if", "then", "else", "elif", "fi", "do", "done", "while", "until", "coproc"}
WRAPPERS = {"sudo", "doas", "env", "command", "builtin", "nohup", "time", "exec", "nice", "ionice",
            "timeout", "xargs", "stdbuf", "chronic", "watch", "parallel", "busybox"}
WRAPPER_VALUE_OPTS = {
    "xargs": {"-a", "-I", "-n", "-P", "-d", "-E", "-L", "-s", "--arg-file", "--delimiter", "--max-args",
              "--max-procs", "--replace", "--eof", "--max-lines", "--max-chars"},
    "watch": {"-n", "--interval", "-d"},
    "sudo": {"-u", "-g", "-C", "-D"},
    "nice": {"-n", "--adjustment"},
    "ionice": {"-c", "-n", "-p"},
    "env": {"-u", "--unset", "-C", "--chdir", "-S"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "parallel": {"-j", "--jobs", "-S", "--sshlogin"},
    "stdbuf": {"-i", "-o", "-e"},
}
RUNNERS = {"uv", "poetry", "pipenv", "conda", "pdm", "hatch", "rye"}
SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
PWSH = {"pwsh", "powershell"}
CODE_INTERP = {"python", "py", "node", "deno", "bun", "perl", "ruby", "php", "psql", "sqlite3"}
INTERP_CODE_FLAGS = {"python": {"-c"}, "py": {"-c"}, "node": {"-e", "-p", "--eval", "--print"},
                     "bun": {"-e", "--eval"}, "deno": {"eval"}, "php": {"-r"}}
DATA_CMDS = {"echo", "printf", "write-output", "write-host", "echo.exe", "write"}
SEARCH_CMDS = {"grep", "egrep", "fgrep", "rg", "ag", "ack", "select-string", "sls"}
SEARCH_ARG_OPTS = {"-A", "-B", "-C", "-m", "--max-count", "-t", "--type", "--type-not", "-j", "--threads",
                   "-d", "-D", "--context", "--after-context", "--before-context", "-g", "--glob", "--iglob",
                   "--include", "--exclude", "--exclude-dir", "-f", "--file", "--color", "--colour",
                   "--encoding", "-M", "--max-columns"}
PS_SEARCH_ARG_OPTS = {"-path", "-literalpath", "-encoding", "-context", "-include", "-exclude"}
META_CMDS = {"ls", "dir", "test", "[", "stat", "test-path"}  # existence/metadata only, never content
REMOVERS = {"rm", "rmdir", "unlink", "shred", "srm", "remove-item", "ri", "del", "erase", "rd"}
MOVERS = {"mv", "move", "move-item", "mi", "rename-item", "ren", "rni", "rename"}
WRITERS = {"tee", "tee-object", "out-file", "set-content", "sc", "add-content", "ac", "clear-content",
           "clc", "truncate", "new-item", "ni", "touch", "patch", "export-csv", "epcsv", "export-clixml"}
COPIERS = {"cp", "copy", "copy-item", "cpi", "install", "ln", "rsync", "scp", "robocopy", "xcopy"}
DESTRUCTIVE = REMOVERS | MOVERS | WRITERS | COPIERS | {"sed"}
PS_PATH_PARAMS = {"-path", "-literalpath", "-filepath", "-lp", "-pspath"}
GIT_GLOBAL_WITH_ARG = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env"}
PS_NET_IO_RE = re.compile(r"\[(?:system\.)?io\.(?:file|directory)\]::", re.I)

OPEN_W_RE = re.compile(r"open\s*\(\s*[rbuf]*[\"'](?P<p>[^\"'\n]*)[\"']\s*,\s*(?:mode\s*=\s*)?[rbuf]*[\"'][^\"'\n]*[wax+]")
CODE_TARGET_RE = re.compile(
    r"(?P<fn>write_text|write_bytes|remove|unlink|rmtree|rename|replace|truncate|touch|rmdir|removedirs"
    r"|writeFileSync|writeFile|appendFileSync|appendFile|rmSync|unlinkSync|renameSync|WriteAllText"
    r"|WriteAllBytes|WriteAllLines|AppendAllText|Delete|Move|Set-Content|Out-File|Add-Content|Remove-Item)"
    r"\s*\(?\s*(?:-\w+\s+)?[rbuf]*[\"'](?P<p>[^\"'\n]*)[\"']")
PATH_METHOD_RE = re.compile(
    r"Path\s*\(\s*[rbuf]*[\"'](?P<p>[^\"'\n]*)[\"']\s*\)\s*\.\s*"
    r"(?P<fn>write_text|write_bytes|unlink|rename|replace|touch|rmdir|open\s*\(\s*[\"'][wax])")
DIR_REMOVE_RE = re.compile(
    r"(?:os\.(?:remove|unlink|rmdir|removedirs)|shutil\.rmtree|fs\.(?:rmSync|rmdirSync|unlinkSync)"
    r"|\]::Delete|Remove-Item)\s*\(?\s*(?:-\w+\s+)?[rbuf]*[\"'](?P<p>[^\"'\n]*)[\"']", re.I)
CODE_REMOVE_FNS = {"remove", "unlink", "rmtree", "rename", "replace", "rmdir", "removedirs", "rmsync",
                   "unlinksync", "renamesync", "delete", "move", "remove-item"}
CODE_WRITE_RE = re.compile(
    r"open\s*\([^)]*,\s*[\"'][^\"']*[wax+]|write_text|write_bytes|\.write\s*\(|unlink|os\.remove|os\.replace"
    r"|rmtree|rename|shutil\.|truncate|writeFile|appendFile|rmSync|Set-Content|Add-Content|Out-File"
    r"|Remove-Item|WriteAll|AppendAll|::Delete|::Move|::Copy", re.I)
CODE_REMOVE_RE = re.compile(r"unlink|remove|rename|os\.replace|rmtree|Remove-Item|::Delete|::Move|rmSync", re.I)
DOTENV_RE = re.compile(r"\b(?:load_dotenv|dotenv_values|find_dotenv)\b|require\(\s*[\"']dotenv|from\s+dotenv\b")

# ---- reasons (every deny names what is still allowed) -------------------------------------------
R_PROT = ("보호 파일(config/stage.yaml·risk_limits.yaml·promotion_criteria.yaml, .claude/settings*.json, "
          ".claude/hooks/)은 셸로 수정·삭제할 수 없습니다. 변경은 사용자가 직접 하세요. "
          "읽기(cat/grep)·git add/diff/log/show는 허용됩니다. 커밋 메시지는 `git commit -F 파일` 또는 -m 인자로 "
          "쓰면 되고 그 안의 경로·기호 언급은 차단되지 않습니다(heredoc은 <<'EOF'처럼 구분자를 따옴표로 감싸세요).")
R_ENV = ("`.env` 계열 파일(.env, .env.local, *.env, .envrc)은 비밀정보라 셸로 읽거나 쓸 수 없습니다. "
         "변수 이름은 `.env.example`을 보세요. 커밋 메시지·grep 패턴·echo 속 언급, ls/test -f로 존재 확인, "
         "`git rm --cached`는 허용됩니다.")
R_LIVE = ("실전 매매 경로(실전 도메인 호출, TRADING_MODE=live 설정)는 Claude가 실행할 수 없습니다. "
          "모의 도메인(openapivts)·TRADING_MODE=paper, grep 패턴·커밋 메시지 속 언급은 허용됩니다.")
R_FORCE = ("강제 푸시(--force, -f, -fu, +refspec)는 사용할 수 없습니다. 필요하면 `git push --force-with-lease`를 "
           "쓰세요. 일반 `git push`는 허용됩니다.")
R_NOVERIFY = ("git hook 우회(--no-verify, commit -n, -c core.hooksPath=…, git config core.hooksPath …)는 사용할 수 "
              "없습니다. hook이 실패하면 원인을 고치세요. 일반 `git commit -m`/`git commit -F 파일`은 허용됩니다.")
R_KILL = ("킬스위치(config/KILL_SWITCH)는 Claude가 해제(삭제·이동)할 수 없습니다. 켜기(touch/New-Item/Write로 "
          "생성)와 읽기는 허용됩니다. 해제는 사용자가 직접 하세요.")
A_LEX = "명령을 해석할 수 없습니다(%s). 따옴표·heredoc이 닫혔는지 확인하고, 의도한 명령이 맞으면 승인해 주세요."
A_DEEP = "명령 중첩이 너무 깊어 자동으로 판단할 수 없습니다. 확인해 주세요."
A_WILD = "변수·와일드카드 경로(%s)가 보호 파일이나 킬스위치를 가리킬 수 있습니다. 대상이 맞는지 확인해 주세요."
A_DIR = "보호 파일이 들어 있는 디렉터리(%s)에 쓰는 명령입니다. 보호 파일을 덮어쓰지 않는지 확인해 주세요."
A_CODE = "인라인 코드가 보호 파일·킬스위치를 언급하면서 파일을 쓰거나 지웁니다. 보호 파일을 건드리지 않는지 확인해 주세요."
A_PIPE = ("파이프로 받은 대상을 지우거나 옮기거나 쓰는 명령(xargs, 파이프 Remove-Item 등)입니다. 대상에 보호 파일·"
          "킬스위치가 없는지 확인해 주세요.")
A_CLEAN = "`git clean -x/-X`는 무시된 파일(config/KILL_SWITCH, .env 등)도 지웁니다. 확인해 주세요."
A_ENC = "인코딩된 PowerShell 명령은 자동으로 판단할 수 없습니다. 확인해 주세요."
A_STASH = "`git stash -a/--all`은 무시된 파일(config/KILL_SWITCH, .env 등)까지 치웁니다. 확인해 주세요."
A_PUSHDEL = "원격 브랜치 삭제·미러 푸시(--mirror, --delete, :ref)입니다. 확인해 주세요."
A_ENVGLOB = "와일드카드(%s)가 `.env` 계열 파일을 고를 수 있습니다. 대상이 맞는지 확인해 주세요."
A_ENVCODE = "인라인 코드가 `.env` 계열 경로를 언급하면서 파일을 읽습니다. `.env`를 읽지 않는지 확인해 주세요."
A_FIND = "find가 보호 파일·킬스위치를 포함할 수 있는 범위(%s)에서 삭제·실행합니다. 확인해 주세요."


class LexError(Exception):
    pass


class Verdict(Exception):
    def __init__(self, reason):
        Exception.__init__(self, reason)
        self.reason = reason


def deny(reason):
    raise Verdict(reason)


class Ctx(object):
    def __init__(self, text):
        self.text = text
        self.asks = []
        self.git = []  # (subcommand, -C dir or "", commit_all)
        self.cwd = ""  # directory entered by an earlier `cd` in the same command line
        self.sub_cwd = ""  # directory of the current command only (git -C dir, env -C dir)

    def ask(self, reason):
        if reason not in self.asks:
            self.asks.append(reason)


class Word(object):
    __slots__ = ("text", "subs", "opaque")

    def __init__(self):
        self.text = ""
        self.subs = []  # command substitutions found outside single quotes
        self.opaque = False  # value comes from a subexpression / scriptblock the hook cannot resolve

    def __repr__(self):
        return "W(%r)" % self.text


class Cmd(object):
    __slots__ = ("argv", "redirs", "heredocs", "piped")

    def __init__(self, piped=False):
        self.argv = []
        self.redirs = []
        self.heredocs = []  # (body, quoted delimiter)
        self.piped = piped  # stdin comes from the previous command's pipe


# ---- lexer --------------------------------------------------------------------------------------

def _read_subst(s, i, opener):
    """s[i] is just after '$(' or '`'. Return (inner, index after the closer)."""
    if opener == "`":
        j = s.find("`", i)
        if j < 0:
            raise LexError("백틱이 닫히지 않음")
        return s[i:j], j + 1
    return _read_balanced(s, i, "(", ")")


def _read_balanced(s, i, open_ch, close_ch):
    """s[i] is just after open_ch. Return (inner, index after the matching close_ch)."""
    depth, j, quote = 1, i, None
    while j < len(s):
        c = s[j]
        if quote:
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return s[i:j], j + 1
        j += 1
    raise LexError("%s 가 닫히지 않음" % open_ch)


def _find_subs(text):
    """Command substitutions inside an unquoted heredoc body or a PowerShell expandable string."""
    out, i = [], 0
    while i < len(text):
        if text.startswith("$(", i):
            inner, i = _read_subst(text, i + 2, "$(")
            out.append(inner)
        elif text[i] == "`":
            inner, i = _read_subst(text, i + 1, "`")
            out.append(inner)
        elif text[i] == "\\":
            i += 2
        else:
            i += 1
    return out


def _ansi_c(raw):
    try:
        return codecs.decode(raw, "unicode_escape") if all(ord(ch) < 128 for ch in raw) else raw
    except Exception:
        return raw


def lex(s, ps=False):
    """Return tokens: Word, operator str, "\\n", or ("HEREDOC", body, quoted)."""
    esc = "`" if ps else "\\"
    toks, i, n = [], 0, len(s)
    pending = []  # heredocs (strip_tabs, delimiter, quoted) waiting for the next newline
    cur = None
    while i < n:
        c = s[i]
        if c == "\n" and pending:
            if cur is not None:
                toks.append(cur)
                cur = None
            toks.append("\n")
            i += 1
            for strip_tabs, delim, quoted in pending:
                body = []
                while True:
                    if i >= n:
                        raise LexError("heredoc %s가 닫히지 않음" % delim)
                    j = s.find("\n", i)
                    line = s[i:] if j < 0 else s[i:j]
                    i = n if j < 0 else j + 1
                    cmp = line.rstrip("\r")
                    if strip_tabs:
                        cmp = cmp.lstrip("\t")
                    if cmp == delim:
                        break
                    body.append(line)
                toks.append(("HEREDOC", "\n".join(body), quoted))
            pending = []
            continue
        if c == esc and s[i + 1:i + 2] == "\n":  # line continuation
            i += 2
            continue
        if c == esc and s[i + 1:i + 3] == "\r\n":
            i += 3
            continue
        if c in " \t\r\n":
            if cur is not None:
                toks.append(cur)
                cur = None
            if c == "\n":
                toks.append("\n")
            i += 1
            continue
        if c == "#" and cur is None:
            j = s.find("\n", i)
            i = n if j < 0 else j
            continue
        if ps and c == "@" and cur is None and s[i + 1:i + 2] in ("'", '"'):
            rest = s[i + 2:]
            m = re.match(r"[ \t]*\r?\n", rest)
            if m:  # here-string @' ... '@ / @" ... "@
                q = s[i + 1]
                start = i + 2 + m.end()
                end = s.find("\n" + q + "@", start - 1)
                if end < 0:
                    raise LexError("here-string이 닫히지 않음")
                w = Word()
                w.text = s[start:end].rstrip("\r") if end >= start else ""
                if q == '"':
                    w.subs.extend(_find_subs(w.text))
                toks.append(w)
                i = end + 3
                continue
        if ps and c in "({":
            # PowerShell (subexpression) and {scriptblock}: one opaque word whose inside is checked as commands.
            close = ")" if c == "(" else "}"
            inner, j = _read_balanced(s, i + 1, c, close)
            if cur is None:
                cur = Word()
            if c == "{" and cur.text.endswith("$"):  # ${env:NAME} variable syntax, not a block
                cur.text += "{" + inner + "}"
            else:
                cur.text += c + inner + close
                cur.subs.append(re.sub(r"([\"'])\s*\+\s*\1", "", inner))  # ('.e'+'nv') -> ('.env')
                cur.opaque = True
            i = j
            continue
        op = None
        for o in OPS:
            if s.startswith(o, i):
                op = o
                break
        if op is not None and op.startswith("*") and not ps:
            op = None
        if op is not None:
            if cur is not None and cur.text.isdigit() and op[0] in "<>" and not cur.subs:
                cur = None  # fd number prefix such as 2> or 2>&1
            if cur is not None:
                toks.append(cur)
                cur = None
            toks.append(op)
            i += len(op)
            if op in ("<<", "<<-") and not ps:
                k = i
                while k < n and s[k] in " \t":
                    k += 1
                m = re.match(r"'([^'\n]*)'|\"([^\"\n]*)\"|(\\?)([^\s'\";&|<>()]+)", s[k:])
                if not m:
                    raise LexError("heredoc 구분자를 읽을 수 없음")
                if m.group(1) is not None:
                    delim, quoted = m.group(1), True
                elif m.group(2) is not None:
                    delim, quoted = m.group(2), True
                else:
                    delim, quoted = m.group(4), bool(m.group(3))
                pending.append((op == "<<-", delim, quoted))
                i = k + m.end()
            continue
        if cur is None:
            cur = Word()
        if c == "$" and not ps and s[i + 1:i + 2] == "'":  # ANSI-C quoting $'...'
            j = i + 2
            while j < n and s[j] != "'":
                j += 2 if s[j] == "\\" else 1
            if j >= n:
                raise LexError("$'...' 가 닫히지 않음")
            cur.text += _ansi_c(s[i + 2:j])
            i = j + 1
        elif c == "'":
            j, buf = i + 1, []
            while True:
                k = s.find("'", j)
                if k < 0:
                    raise LexError("작은따옴표가 닫히지 않음")
                buf.append(s[j:k])
                if ps and s[k + 1:k + 2] == "'":
                    buf.append("'")
                    j = k + 2
                    continue
                break
            cur.text += "".join(buf)
            i = k + 1
        elif c == '"':
            i += 1
            while True:
                if i >= n:
                    raise LexError("큰따옴표가 닫히지 않음")
                d = s[i]
                if d == '"':
                    if ps and s[i + 1:i + 2] == '"':
                        cur.text += '"'
                        i += 2
                        continue
                    i += 1
                    break
                if d == esc and i + 1 < n:
                    nxt = s[i + 1]
                    if ps or nxt in "$`\"\\\n":
                        if nxt != "\n":
                            cur.text += nxt
                        i += 2
                    else:  # bash keeps the backslash before other characters ("C:\x" stays C:\x)
                        cur.text += d
                        i += 1
                elif s.startswith("$(", i):
                    inner, i = _read_subst(s, i + 2, "$(")
                    cur.subs.append(inner)
                    cur.text += "$(" + inner + ")"
                elif d == "`" and not ps:
                    inner, i = _read_subst(s, i + 1, "`")
                    cur.subs.append(inner)
                    cur.text += "`" + inner + "`"
                else:
                    cur.text += d
                    i += 1
        elif c == esc and i + 1 < n:
            cur.text += s[i + 1]
            i += 2
        elif s.startswith("$(", i):
            inner, i = _read_subst(s, i + 2, "$(")
            cur.subs.append(inner)
            cur.text += "$(" + inner + ")"
            cur.opaque = True
        elif c == "`" and not ps:
            inner, i = _read_subst(s, i + 1, "`")
            cur.subs.append(inner)
            cur.text += "`" + inner + "`"
        else:
            cur.text += c
            i += 1
    if cur is not None:
        toks.append(cur)
    if pending:
        raise LexError("heredoc %s가 닫히지 않음" % pending[0][1])
    return toks


def parse(toks):
    cmds, cur, awaiting, k = [], Cmd(), [], 0
    while k < len(toks):
        t = toks[k]
        if isinstance(t, tuple):
            target = awaiting.pop(0) if awaiting else (cmds[-1] if cmds else cur)
            target.heredocs.append((t[1], t[2]))
        elif isinstance(t, Word):
            cur.argv.append(t)
        elif t in SEP_OPS:
            if cur.argv or cur.redirs:
                cmds.append(cur)
            cur = Cmd(piped=t in ("|", "|&"))
        else:  # redirect operator
            if t in ("<<", "<<-"):
                cur.redirs.append((t, None))
                awaiting.append(cur)
            else:
                target = toks[k + 1] if k + 1 < len(toks) and isinstance(toks[k + 1], Word) else None
                cur.redirs.append((t, target))
                if target is not None:
                    k += 1
        k += 1
    if cur.argv or cur.redirs:
        cmds.append(cur)
    return cmds


# ---- paths --------------------------------------------------------------------------------------

def _norm(text):
    t = text.replace("\\", "/").lower().strip()
    out = []
    for i, seg in enumerate(t.split("/")):
        if ":" in seg and not (i == 0 and re.match(r"^[a-z]:", seg)):
            seg = seg.split(":", 1)[0]  # NTFS alternate data stream (stage.yaml::$DATA)
        if seg not in (".", ".."):
            seg = seg.rstrip(" .")
        out.append(seg)
    return "/".join(out)


_HOOK_NAMES = []


def _hook_names():
    if not _HOOK_NAMES:
        try:
            names = [f.lower() for f in os.listdir(os.path.dirname(os.path.abspath(__file__))) if f.endswith(".py")]
        except OSError:
            names = []
        _HOOK_NAMES.extend(names or ["guard_bash.py"])
    return _HOOK_NAMES


def _samples(kind):
    if kind == "kill":
        return [KILL_REL]
    return list(PROT_RELS) + [d + "/" + h for d in PROT_DIRS for h in _hook_names()]


def _seg_match(sample, pattern):
    """Glob match by path segments; a pattern matching a leading part of sample (its directory) counts."""
    ps_, ss = [p for p in pattern.split("/") if p], sample.split("/")
    if "**" in ps_:
        return fnmatch.fnmatchcase(sample, pattern.replace("**", "*"))
    if not ps_ or len(ps_) > len(ss):
        return False
    return all(fnmatch.fnmatchcase(s, p) for s, p in zip(ss, ps_))


def _glob_hits(pat, root, kind):
    rel = _common.rel_path(pat, root)
    psegs = [p for p in pat.split("/") if p]
    for s in _samples(kind):
        n = s.count("/") + 1
        if rel is not None and _seg_match(s, rel):
            return True
        if psegs and _seg_match(s, "/".join(psegs[-n:])) and len(psegs) >= n:
            return True
    return False


def path_level(text, root, kind, mode):
    """'deny' / 'ask' / None for a path in a write position.

    kind: 'prot' (protected config/hook files) or 'kill' (config/KILL_SWITCH).
    mode: 'remove' (operand is deleted/moved away) or 'write' (operand is written/created).
    """
    raw = (text or "").strip()
    if raw.lower() in NULL_TARGETS:
        return None
    is_brace = re.match(r"^\{[^{}]*,[^{}]*\}", raw) is not None  # bash {a,b} at the start of a word
    if (raw[:1] in "({" or raw.startswith("@(")) and not is_brace:
        # PowerShell subexpression/scriptblock: the path is computed at run time. Ask only when it can
        # plausibly reach a protected file, i.e. it names config/, .claude or the kill switch.
        return "ask" if MENTION_RE.search(raw.replace("\\", "/")) else None
    t = _norm(raw)
    segs = t.split("/")
    if "__pycache__" in segs and ".." not in segs:
        return None
    seg_re = PROT_SEG_RE if kind == "prot" else KILL_RE
    if re.search(r"\{[^{}]*,[^{}]*\}", t):  # bash brace expansion: config/{stage,x}.yaml
        if seg_re.search(t):
            return "deny"
        levels = [path_level(x, root, kind, mode) for x in _expand_braces(t)]
        return "ask" if any(levels) else None
    if re.search(r"~\d", t):  # 8.3 short name (STAGE~1.YAM, CLAUDE~1): compare by stem
        t83 = "/".join("*" + re.sub(r"~\d.*$", "", s) + "*" if re.search(r"~\d", s) else s for s in segs)
        return "ask" if _glob_hits(t83, root, kind) else None
    if VAR_RE.search(t) or any(ch in t for ch in GLOB_CHARS):
        return "ask" if _glob_hits(_norm(VAR_RE.sub("*", t)), root, kind) else None
    exact = PROT_RELS if kind == "prot" else (KILL_REL,)
    dirs = PROT_DIRS if kind == "prot" else ()
    if seg_re.search(t):
        return "deny"
    rel = _common.rel_path(t, root)
    if rel is not None:
        if rel in exact or any(rel == d or rel.startswith(d + "/") for d in dirs):
            return "deny"
        if any(p.startswith(rel + "/") for p in exact + dirs):
            return "deny" if mode == "remove" else "ask"
        return None
    if _common.covers_root(t, root):
        return "deny" if mode == "remove" else "ask"
    return None


def _expand_braces(pat):
    m = re.search(r"\{([^{}]*)\}", pat)
    if not m or "," not in m.group(1):
        return [pat]
    out = []
    for alt in m.group(1).split(","):
        out.extend(_expand_braces(pat[:m.start()] + alt + pat[m.end():]))
    return out[:64]


def judge(ctx, text, root, kind, mode):
    level = path_level(text, root, kind, mode)
    rawt = (text or "").strip()
    cwd = ctx.cwd
    if ctx.sub_cwd:
        sub_abs = ctx.sub_cwd[:1] in "/\\" or re.match(r"^[A-Za-z]:", ctx.sub_cwd)
        cwd = ctx.sub_cwd if sub_abs or not cwd else cwd.rstrip("/\\") + "/" + ctx.sub_cwd
    if cwd and rawt and rawt[:1] not in "/\\$({~" and not re.match(r"^[A-Za-z]:", rawt):
        alt = path_level(cwd.rstrip("/\\") + "/" + rawt, root, kind, mode)  # after `cd config && rm x`
        cwd_abs = cwd[:1] in "/\\" or re.match(r"^[A-Za-z]:", cwd)
        if VAR_RE.search(cwd) and level is None and alt is None:
            # unresolvable directory ($HOME/x): ask when the operand carries a protected file's name
            leaf = _norm(rawt).split("/")[0]
            names = {s.split("/")[i] for s in _samples(kind) for i in range(s.count("/") + 1)}
            if leaf in names:
                alt = "ask"
        if cwd_abs and not VAR_RE.search(cwd):
            level = alt  # the relative path really lives under that absolute directory
        elif alt == "deny" or (alt == "ask" and level is None):
            level = alt
    if level == "deny":
        deny(R_KILL if kind == "kill" else R_PROT)
    if level == "ask":
        wild = VAR_RE.search(text) or any(ch in text for ch in GLOB_CHARS + "{(~")
        ctx.ask((A_WILD if wild else A_DIR) % text)


# ---- argv helpers -------------------------------------------------------------------------------

def _is_opt(t):
    return t.startswith("-") and len(t) > 1


def _cmd_name(word):
    name = word.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if name.endswith(".exe"):
        name = name[:-4]
    if re.match(r"^python[\d.]*w?$", name):
        name = "python"
    return name


def _argv0(argv):
    """Return (name, index, wrappers) of the effective command, skipping assignments, keywords, wrappers."""
    k, via = 0, []
    while k < len(argv):
        w = argv[k].text
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w):
            k += 1
            continue
        name = _cmd_name(w)
        if name in KEYWORDS:
            k += 1
            continue
        if name in WRAPPERS and k + 1 < len(argv):
            via.append(name)
            k += 1
            value_opts = WRAPPER_VALUE_OPTS.get(name, ())
            while k < len(argv) and _is_opt(argv[k].text):
                k += 2 if argv[k].text in value_opts else 1
            if name == "timeout" and k < len(argv) and re.match(r"^[\d.]+[smhd]?$", argv[k].text):
                k += 1
            continue
        if name in RUNNERS and k + 1 < len(argv) and argv[k + 1].text == "run":
            k += 2
            while k < len(argv) and _is_opt(argv[k].text):
                k += 1
            continue
        return name, k, via
    return "", len(argv), via


def _git_sub(args):
    """args: git arguments after 'git'. Return (subcommand, index, -C dir)."""
    k, cdir = 0, ""
    while k < len(args):
        a = args[k].text
        if a in GIT_GLOBAL_WITH_ARG:
            if a == "-C" and k + 1 < len(args):
                cdir = os.path.join(cdir, args[k + 1].text) if cdir else args[k + 1].text
            k += 2
            continue
        if _is_opt(a):
            k += 1
            continue
        return a.lower(), k, cdir
    return "", len(args), cdir


def _search_idx(args, base, name):
    idx, k, have = set(), 0, False
    while k < len(args):
        a = args[k].text
        low = a.lower()
        if name == "findstr" and a.startswith("/"):
            if low.startswith("/c:"):
                idx.add(base + k)
                have = True
            k += 1
            continue
        if low in ("-e", "--regexp", "-pattern") and k + 1 < len(args):
            idx.add(base + k + 1)
            have = True
            k += 2
            continue
        if low.startswith("--regexp="):
            idx.add(base + k)
            have = True
        elif a in SEARCH_ARG_OPTS or (name in ("select-string", "sls") and low in PS_SEARCH_ARG_OPTS):
            k += 2
            continue
        elif not _is_opt(a) and not have:
            idx.add(base + k)
            have = True
        k += 1
    return idx


GIT_LOG_SUBS = {"log", "show", "rev-list", "shortlog", "whatchanged", "reflog", "diff"}
GH_DATA_OPTS = {"-t", "--title", "-b", "--body", "-n", "--notes", "--subject", "-m", "--message",
                "-f", "--raw-field", "-q", "--jq", "--search", "-S"}


def _data_idx(name, argv, start, ps=False):
    """Indexes of argv words that are inert data (messages, search patterns, echo text, -Value)."""
    base = start + 1
    args = argv[base:]
    if name in DATA_CMDS:
        return set(range(base, len(argv)))
    if _ps_style(name, ps) and name in (WRITERS | REMOVERS | MOVERS | COPIERS):
        return {base + i for i in _ps_roles(name, args)[2]}
    idx = set()
    # inline code / nested command words are judged by check_code or recursion, not by raw text
    texts = [w.text for w in args]
    flags = INTERP_CODE_FLAGS.get(name, set())
    for j, t in enumerate(texts):
        if j + 1 >= len(texts):
            break
        lt = t.lower()
        if t in flags or (name in ("perl", "ruby") and re.match(r"^-[a-zA-Z]*[eE]$", t)) \
                or (name in SHELLS and re.match(r"^-[a-z]*c[a-z]*$", t)):
            idx.add(base + j + 1)
        elif (name in PWSH and _ps_command_flag(lt)) or (name == "cmd" and lt in ("/c", "/k", "/r")):
            idx |= set(range(base + j + 1, len(argv)))
            break
    if name in ("eval", "iex", "invoke-expression"):
        idx |= set(range(base, len(argv)))
    if name == "git":
        sub, sk, _ = _git_sub(args)
        rb = base + sk + 1
        rest = args[sk + 1:]
        opts = {"-m", "--message", "--trailer"}
        attached = r"^(?:--message=|--trailer=|-m.)"
        if sub in GIT_LOG_SUBS:
            opts |= {"--grep", "-S", "-G", "--author", "--committer"}
            attached = r"^(?:--message=|--trailer=|--grep=|--author=|--committer=|-m.|-S.|-G.)"
        for j, w in enumerate(rest):
            a = w.text
            if a in opts and j + 1 < len(rest):
                idx.add(rb + j + 1)
            elif re.match(attached, a):
                idx.add(rb + j)
            elif re.match(r"^-[a-zA-Z]+m$", a) and j + 1 < len(rest):  # bundled -am "message"
                idx.add(rb + j + 1)
        if sub == "grep":
            idx |= _search_idx(rest, rb, "grep")
    elif name == "gh":
        for j, w in enumerate(args):
            a = w.text
            if a in GH_DATA_OPTS and j + 1 < len(args):
                idx.add(base + j + 1)
            elif re.match(r"^--(?:title|body|notes|subject|message|raw-field|jq|search)=", a):
                idx.add(base + j)
    elif name in SEARCH_CMDS or name == "findstr":
        idx |= _search_idx(args, base, name)
    return idx


def _subtokens(text):
    for part in re.split(r"[\s\"'`;|&()<>=:,]+", text):
        if part:
            yield part


def _mentions_env(text):
    for tok in _subtokens(text):
        if _common.is_env_file(tok):
            return True
        if any(ch in tok for ch in GLOB_CHARS) and "env" in tok.lower():
            base = tok.replace("\\", "/").rstrip("/").split("/")[-1].lower()
            if any(fnmatch.fnmatchcase(s, base) for s in (".env", ".env.local", "x.env", ".envrc")):
                return True
    return False


ENV_SAMPLES = (".env", ".env.local", "x.env", ".envrc")


def _env_glob_ambiguous(text):
    """A dot-glob without the word env that still selects env files: `.e*`, `.[e]nv`, `.??v`."""
    for tok in _subtokens(text):
        if not any(ch in tok for ch in GLOB_CHARS) or "env" in tok.lower():
            continue
        base = tok.replace("\\", "/").rstrip("/").split("/")[-1].lower()
        if base.startswith(".") and any(fnmatch.fnmatchcase(s, base) for s in ENV_SAMPLES):
            return True
    return False


READ_FNS = {"open", "read_text", "read_bytes", "readfilesync", "readfile", "createreadstream", "readalltext",
            "readalllines", "readallbytes", "path", "file", "copy", "copyfile", "copy2", "copyfilesync",
            "dotenv_values", "load_dotenv", "safe_load", "load", "fopen", "file_get_contents", "get-content",
            "gc", "cat", "source", "readlines", "loadtxt", "read_csv"}
CALL_LIT_RE = re.compile(r"(?P<fn>[\w.$-]+)\s*\(\s*(?:\w+\s*=\s*)?[rbuf]*[\"'](?P<p>[^\"'\n]*)[\"']")
READ_API_RE = re.compile(r"\bopen\s*\(|read_text|read_bytes|readFile|ReadAll|Get-Content|file_get_contents|fopen"
                         r"|\.read\s*\(|readlines|copyfile|shutil\.", re.I)


def _commit_flags(rest):
    """Parse `git commit` options getopt-style. Return (no_verify, commit_all)."""
    no_verify = commit_all = False
    long_arg = {"--message", "--file", "--reuse-message", "--reedit-message", "--fixup", "--squash",
                "--author", "--date", "--template", "--cleanup", "--trailer", "--pathspec-from-file"}
    skip = False
    for a in rest:
        if skip:
            skip = False
            continue
        if a == "--":
            break
        if a.startswith("--"):
            name = a.split("=", 1)[0]
            if _is_no_verify_flag(name):
                no_verify = True
            elif name == "--all":
                commit_all = True
            elif name in long_arg and "=" not in a:
                skip = True
        elif _is_opt(a):
            body = a[1:]
            for j, ch in enumerate(body):
                if ch == "n":
                    no_verify = True
                elif ch == "a":
                    commit_all = True
                elif ch in "mFCct":
                    skip = j == len(body) - 1  # value is the next word unless attached
                    break
                elif ch in "Su":
                    break  # optional value attached to the rest of the bundle
    return no_verify, commit_all


def _push_forced(rest):
    long_arg = {"--repo", "--receive-pack", "--exec", "--push-option"}
    skip = False
    for a in rest:
        if skip:
            skip = False
            continue
        if a.startswith("--"):
            name = a.split("=", 1)[0]
            if name == "--force":
                return True
            if name in long_arg and "=" not in a:
                skip = True
        elif _is_opt(a):
            body = a[1:]
            for ch in body:
                if ch == "f":
                    return True
                if ch == "o":
                    skip = body.endswith("o")
                    break
        elif a.startswith("+") and len(a) > 1:
            return True
    return False


def _is_no_verify_flag(a):
    name = a.split("=", 1)[0]
    return len(name) >= len("--no-v") and "--no-verify".startswith(name)


def _alias_bad(value):
    """A git alias body that bypasses hooks or force-pushes."""
    toks = value.replace("'", " ").replace('"', " ").split()
    low = [t.lower() for t in toks]
    if any(_is_no_verify_flag(t) or "core.hookspath" in t for t in low):
        return True
    if "commit" in low and _commit_flags(toks[low.index("commit") + 1:])[0]:
        return True
    if "push" in low and _push_forced(toks[low.index("push") + 1:]):
        return True
    return False


def _ps_encoded_flag(lt):
    return lt in ("-e", "-ec", "-en", "-enc") or (len(lt) >= 4 and "-encodedcommand".startswith(lt))


def _ps_command_flag(lt):
    return lt in ("-c", "-command", "-commandwithargs", "-cwa") or (len(lt) >= 4 and "-command".startswith(lt))


def _dest_and_sources(texts):
    dest, srcs, skip = None, [], False
    for k, t in enumerate(texts):
        if skip:
            skip = False
            continue
        low = t.lower()
        if low in ("-t", "--target-directory", "-destination", "-dest", "-newname") and k + 1 < len(texts):
            dest = texts[k + 1]
            skip = True
            continue
        if low.startswith("--target-directory="):
            dest = t.split("=", 1)[1]
            continue
        if _is_opt(t):
            continue
        srcs.append(t)
    if dest is None and len(srcs) >= 2:
        dest = srcs.pop()
    return srcs, dest


# PowerShell parameters that take a value (resolved by unambiguous-prefix, first match wins: -Pa -> path)
PS_VALUE_PARAMS = ("path", "literalpath", "filepath", "pspath", "destination", "destinationpath", "newname",
                   "value", "inputobject", "encoding", "itemtype", "type", "name", "filter", "include",
                   "exclude", "credential", "stream", "delimiter", "width", "erroraction", "warningaction",
                   "errorvariable", "outvariable", "argumentlist", "workingdirectory", "scriptblock",
                   "informationaction", "informationvariable", "outbuffer", "pipelinevariable")
# common-parameter aliases (exact match, checked before prefix resolution)
PS_PARAM_ALIASES = {"ea": "erroraction", "wa": "warningaction", "ev": "errorvariable", "ov": "outvariable",
                    "iv": "informationvariable", "ia": "informationaction", "ob": "outbuffer",
                    "pv": "pipelinevariable", "lp": "literalpath", "pspath": "pspath"}
PS_PATHS = {"path", "literalpath", "filepath", "pspath", "lp"}
PS_DESTS = {"destination", "destinationpath", "newname"}
PS_CMDLET_NAMES = REMOVERS | MOVERS | WRITERS | COPIERS | {"expand-archive", "start-process", "saps", "start"}


def _ps_params(args):
    """Parse PowerShell-style arguments (Word list).

    Return (named, positional): named is a list of (param, value_index or None, value_text); positional is
    a list of (index, text). `-Param:value` and prefix abbreviations are understood; unknown params are switches.
    """
    named, pos, k = [], [], 0
    while k < len(args):
        t = args[k].text
        if t.startswith("-") and len(t) > 1 and (t[1].isalpha() or t[1] == "_"):
            pname, sep, attached = t[1:].partition(":")
            low = pname.lower()
            if low in PS_PARAM_ALIASES:
                low = PS_PARAM_ALIASES[low]
            full = low if low in PS_VALUE_PARAMS or low == "lp" else \
                next((p for p in PS_VALUE_PARAMS if p.startswith(low)), None)
            if sep:
                named.append((full or low, k, attached))
            elif full is not None and k + 1 < len(args):
                named.append((full, k + 1, args[k + 1].text))
                k += 1
            else:
                named.append((full or low, None, None))
        else:
            pos.append((k, t))
        k += 1
    return named, pos


def _ps_roles(name, args):
    """For a PowerShell file cmdlet return (targets, dest, data_indexes) with indexes relative to args.

    targets: paths acted on (removed / moved away / written); dest: destination path or None.
    Everything else (-Value, -InputObject, second positional of a writer, switches) is data.
    """
    named, pos = _ps_params(args)
    paths = [(i, v) for p, i, v in named if p in PS_PATHS and v is not None]
    dests = [(i, v) for p, i, v in named if p in PS_DESTS and v is not None]
    names = [v for p, i, v in named if p == "name" and v is not None]
    targets, dest = [], None
    if name in WRITERS:
        targets = paths or pos[:1]
        if name in ("new-item", "ni") and names:
            base = [v for _i, v in targets] or ["."]
            targets = [(None, b.rstrip("/\\") + "/" + nm) for b in base for nm in names]
    elif name in REMOVERS:
        targets = paths + pos
    else:  # movers, copiers, expand-archive
        targets = paths or pos[:1]
        rest = pos if paths else pos[1:]
        if dests:
            dest = dests[0][1]
        elif rest:
            dest = rest[0][1]
    keep = {i for i, _v in targets if i is not None}
    keep |= {i for i, _v in dests}
    if dest is not None:
        keep |= {i for i, v in pos if v == dest}
    data = {i for i in range(len(args)) if i not in keep}
    return [v for _i, v in targets], dest, data


def _ps_style(name, ps):
    return name in PS_CMDLET_NAMES and (ps or "-" in name)


def _script_files(texts, script_flags):
    """Operands of sed/perl that are files: drop -e/-f values and the inline script."""
    files, skip, have_script = [], False, False
    for t in texts:
        if skip:
            skip = False
            continue
        if t in script_flags or (re.match(r"^-[a-zA-Z]*[ef]$", t) and t not in ("-i",)):
            skip = True
            have_script = True
            continue
        if t.startswith("--expression=") or t.startswith("--file="):
            have_script = True
            continue
        if _is_opt(t):
            continue
        if not have_script:
            have_script = True  # first operand is the script
            continue
        files.append(t)
    return files


# ---- checks -------------------------------------------------------------------------------------

def check_code(code, root, ctx):
    """Inline interpreter code (python -c, node -e, interpreter heredoc bodies, piped scripts)."""
    code = re.sub(r"([\"'])\s*\+\s*\1", "", code)  # join 'config/' + 'stage.yaml' and '.e' + 'nv'
    lits = [a or b for a, b in re.findall(r"\"([^\"\n]*)\"|'([^'\n]*)'", code)]
    if DOTENV_RE.search(code):
        deny(R_ENV)
    if any(_mentions_env(x) for x in lits):
        # a mention (print('.env is loaded ...')) is fine; opening/reading an env path is not
        for m in CALL_LIT_RE.finditer(code):
            if m.group("fn").split(".")[-1].lower() in READ_FNS and _mentions_env(m.group("p")):
                deny(R_ENV)
        if READ_API_RE.search(code):
            ctx.ask(A_ENVCODE)
    if LIVE_DOMAIN in code.lower() or LIVE_VALUE_RE.search(code) or LIVE_PS_RE.search(code) \
            or LIVE_NET_RE.search(code) or LIVE_CODE_RE.search(code):
        deny(R_LIVE)
    # removing a directory that holds protected files: [IO.Directory]::Delete('config', $true), shutil.rmtree('.claude')
    for m in DIR_REMOVE_RE.finditer(code):
        if path_level(m.group("p"), root, "prot", "remove") == "deny":
            deny(R_PROT)
        if path_level(m.group("p"), root, "kill", "remove") == "deny":
            deny(R_KILL)
    prot = [x for x in lits if path_level(x, root, "prot", "write") == "deny"]
    kill = [x for x in lits if path_level(x, root, "kill", "write") == "deny"]
    targets = [m.group("p") for rx in (OPEN_W_RE, CODE_TARGET_RE, PATH_METHOD_RE) for m in rx.finditer(code)]
    if prot:
        if any(path_level(p, root, "prot", "write") == "deny" for p in targets):
            deny(R_PROT)
        if CODE_WRITE_RE.search(code):
            ctx.ask(A_CODE)
    if kill:
        removing = [m.group("p") for rx in (CODE_TARGET_RE, PATH_METHOD_RE) for m in rx.finditer(code)
                    if m.group("fn").lower() in CODE_REMOVE_FNS]
        if any(path_level(p, root, "kill", "remove") == "deny" for p in removing):
            deny(R_KILL)
        if CODE_REMOVE_RE.search(code):
            ctx.ask(A_CODE)


def check_command_text(text, root, ps, ctx, depth=0):
    if depth > MAX_DEPTH:
        ctx.ask(A_DEEP)
        return
    try:
        cmds = parse(lex(text, ps=ps))
    except LexError as e:
        ctx.ask(A_LEX % e)
        return
    if ps and LIVE_NET_RE.search(text):  # [Environment]::SetEnvironmentVariable('TRADING_MODE','live')
        deny(R_LIVE)
    if ps and PS_NET_IO_RE.search(text):
        check_code(text, root, ctx)
    for i, c in enumerate(cmds):
        feeds = cmds[i + 1] if i + 1 < len(cmds) and cmds[i + 1].piped else None
        check_simple(c, root, ps, ctx, depth, feeds)


def _stdin_consumer(c):
    """'shell' / 'pwsh' / 'code' when command c runs its stdin as code, else None."""
    name, start, _ = _argv0(c.argv)
    rest = [w.text for w in c.argv[start + 1:]] if name else []
    pos = [t for t in rest if not _is_opt(t)]
    if name in ("iex", "invoke-expression"):
        return "pwsh"
    if name in SHELLS and (not pos or "-s" in rest):
        return "shell"
    if name in PWSH and ("-" in rest or ("-command" in [t.lower() for t in rest] and "-" in pos)):
        return "pwsh"
    if name in CODE_INTERP and (not pos or pos == ["-"]) and not any(t in ("-c", "-m", "-e") for t in rest):
        return "code"
    return None


def _run_payload(payload, kind, root, ctx, depth):
    if kind == "shell":
        check_command_text(payload, root, False, ctx, depth + 1)
    elif kind == "pwsh":
        check_command_text(payload, root, True, ctx, depth + 1)
    elif kind == "code":
        check_code(payload, root, ctx)


PS_ASSIGN_RE = re.compile(r"^(?:\[[^\]]*\])*\$(?:\{[^}]*\}|[\w:]+)\s*(?:[+\-*/]?=)(?P<rhs>.*)$", re.S)
PS_CMP_OPS = re.compile(r"^-[ci]?(?:like|notlike|match|notmatch|eq|ne|gt|ge|lt|le|contains|notcontains|in|notin"
                        r"|replace|split|join|is|isnot|as)$", re.I)


def _ps_assignment(c):
    """`$x = <command>` / `$null=ri x` / `[type]$x = ...`: return a Cmd for the right-hand side, or None."""
    argv = c.argv
    if not argv:
        return None
    first = argv[0].text
    if len(argv) >= 2 and argv[1].text in ("=", "+=", "-=") and re.match(r"^(?:\[[^\]]*\])*\$", first):
        rhs_words = argv[2:]
    else:
        m = PS_ASSIGN_RE.match(first)
        if not m:
            return None
        rhs_words = argv[1:]
        if m.group("rhs"):
            w = Word()
            w.text = m.group("rhs")
            rhs_words = [w] + rhs_words
    new = Cmd(piped=c.piped)
    new.argv = list(rhs_words)
    new.redirs = c.redirs
    new.heredocs = c.heredocs
    return new


def check_simple(c, root, ps, ctx, depth, feeds=None):
    if ps:
        rhs = _ps_assignment(c)
        if rhs is not None:
            if LIVE_PS_RE.search(" ".join(w.text for w in c.argv[:3])):  # $env:TRADING_MODE = 'live'
                deny(R_LIVE)
            first = rhs.argv[0].text if rhs.argv else ""
            if rhs.argv and re.match(r"^[&.]?[\w.\\/:-]+$", first) and not re.match(r"^[\d.]+$", first):
                return check_simple(rhs, root, ps, ctx, depth, feeds)  # the value is a command: judge it
            for w in c.argv:  # plain value: only its subexpressions run
                for sub in w.subs:
                    check_command_text(sub, root, ps, ctx, depth + 1)
            for op, w in c.redirs:
                if w is not None and op in WRITE_REDIRS:
                    judge(ctx, w.text, root, "prot", "write")
            return
    argv = c.argv
    ctx.sub_cwd = ""
    name, start, via = _argv0(argv)
    data = _data_idx(name, argv, start, ps) if name else set()
    if ps:  # PowerShell (subexpression)/{scriptblock} words: their inside is checked as commands by recursion
        data |= {k for k, w in enumerate(argv) if w.opaque and w.text[:1] in "({"}
        if argv and argv[0].text.startswith("$"):
            # expression statement ($_.Name -like '.env*'): no command runs, values are data
            data |= set(range(len(argv)))
        for k, w in enumerate(argv):  # right operand of a comparison operator is a value
            if k > 0 and PS_CMP_OPS.match(argv[k - 1].text):
                data.add(k)
    # env -C dir / env --chdir=dir: later relative paths live under dir
    env_dir = ""
    for k in range(min(start, len(argv))):
        t = argv[k].text
        d = argv[k + 1].text if t in ("-C", "--chdir") and k + 1 < start else \
            (t.split("=", 1)[1] if t.startswith("--chdir=") else None)
        if d and "env" in via:
            env_dir = d
    args = argv[start + 1:] if name else []
    texts = [w.text for w in args]
    nonopt = [t for t in texts if not _is_opt(t)]

    # command substitutions run wherever they appear (also inside messages)
    for w in argv + [t for _op, t in c.redirs if t is not None]:
        for sub in w.subs:
            check_command_text(sub, root, ps, ctx, depth + 1)

    # stdin of the next command: echo/cat-heredoc piped into a shell or interpreter is code
    if feeds is not None:
        kind = _stdin_consumer(feeds)
        if kind:
            words = argv[start + 1:] if name in DATA_CMDS else argv
            payload = " ".join(w.text for w in words)
            for body, _q in c.heredocs:
                payload += "\n" + body
            _run_payload(payload, kind, root, ctx, depth)

    # ---- live trading
    for k, w in enumerate(argv):
        if k in data:
            continue
        if LIVE_DOMAIN in w.text.lower():
            deny(R_LIVE)
        if k < start and LIVE_VALUE_RE.match(w.text):
            deny(R_LIVE)
        if name in ("export", "set", "setx", "declare", "typeset", "local", "readonly") and LIVE_VALUE_RE.search(w.text):
            deny(R_LIVE)
        if k > 0 and argv[k - 1].text in ("-e", "--env") and LIVE_VALUE_RE.match(w.text):
            deny(R_LIVE)
        if w.text.startswith("--env=") and LIVE_VALUE_RE.search(w.text):
            deny(R_LIVE)
    if not name and any(LIVE_VALUE_RE.match(w.text) for w in argv):
        deny(R_LIVE)
    if name == "setx" and len(nonopt) >= 2 and nonopt[0].upper() == "TRADING_MODE" and nonopt[1].lower() == "live":
        deny(R_LIVE)
    if ps:
        joined = " ".join(w.text for k, w in enumerate(argv) if k not in data)
        if LIVE_PS_RE.search(joined) or LIVE_NET_RE.search(joined):
            deny(R_LIVE)
        low = [t.lower() for t in texts]
        if name in ("set-item", "si", "new-item", "ni", "set-content", "sc", "add-content", "ac") \
                and any(PS_ENV_TM_RE.match(t) for t in low) \
                and any(t in ("live", "-value:live") for t in low):
            deny(R_LIVE)
    # git hook bypass through the environment: GIT_CONFIG_PARAMETERS / GIT_CONFIG_KEY_n=core.hooksPath
    for k, w in enumerate(argv):
        if (k < start or name in ("export", "set", "setx", "env") or not name) and HOOKSPATH_ENV_RE.match(w.text):
            deny(R_NOVERIFY)

    # ---- git: hook bypass, force push, bookkeeping for the secret scan
    sub = ""
    if name == "git":
        sub, sk, cdir = _git_sub(args)
        globals_ = texts[:sk]
        rest = texts[sk + 1:]
        rest_nodata = [argv[start + 1 + sk + 1 + j].text for j in range(len(rest))
                       if start + 1 + sk + 1 + j not in data]
        if any("core.hookspath" in g.lower() for g in globals_):
            deny(R_NOVERIFY)
        if sub == "config" and any(a.lower().startswith("core.hookspath") for a in rest) \
                and len([a for a in rest if not _is_opt(a)]) >= 2:
            deny(R_NOVERIFY)
        commit_all = False
        if sub == "commit":
            no_verify, commit_all = _commit_flags(rest)
            if no_verify:
                deny(R_NOVERIFY)
        elif any(_is_no_verify_flag(a) for a in rest_nodata):
            deny(R_NOVERIFY)
        if sub == "push" and _push_forced(rest_nodata):
            deny(R_FORCE)
        for j, g in enumerate(globals_):  # git -c alias.x='commit --no-verify'
            val = globals_[j + 1] if g == "-c" and j + 1 < len(globals_) else (g[2:] if g.startswith("-c") else "")
            if val.lower().startswith("alias.") and _alias_bad(val.split("=", 1)[1] if "=" in val else ""):
                deny(R_NOVERIFY)
        if sub == "config":
            for j, a in enumerate(rest):
                if a.lower().startswith("alias.") and j + 1 < len(rest) and _alias_bad(" ".join(rest[j + 1:])):
                    deny(R_NOVERIFY)
        if sub == "clean" and any(re.match(r"^-[a-zA-Z]*[xX]", a) for a in rest):
            ctx.ask(A_CLEAN)
        if sub == "stash" and any(a in ("-a", "--all") for a in rest):  # -u skips ignored files (KILL_SWITCH)
            ctx.ask(A_STASH)
        if sub == "push" and any(a in ("--mirror", "--delete", "-d", "--prune") or
                                 (a.startswith(":") and len(a) > 1) for a in rest_nodata):
            ctx.ask(A_PUSHDEL)
        ctx.git.append((sub, cdir, commit_all))

    # ---- env files
    meta_only = name in META_CMDS or (name == "git" and (
        sub in ("status", "check-ignore", "ls-files") or (sub == "rm" and "--cached" in texts)))
    if not meta_only:
        for k, w in enumerate(argv):
            if k not in data and _mentions_env(w.text):
                deny(R_ENV)
            if k not in data and _env_glob_ambiguous(w.text):
                ctx.ask(A_ENVGLOB % w.text)
    for _op, w in c.redirs:
        if w is not None and _mentions_env(w.text):
            deny(R_ENV)

    # ---- redirect writes
    for op, w in c.redirs:
        if w is None or op not in WRITE_REDIRS:
            continue
        if op == ">&" and (w.text.isdigit() or w.text == "-"):
            continue
        judge(ctx, w.text, root, "prot", "write")

    # ---- heredoc / here-string bodies: data for cat/git/gh/tee, code for shells and interpreters
    for body, quoted in c.heredocs:
        if not quoted:
            try:
                for s in _find_subs(body):
                    check_command_text(s, root, False, ctx, depth + 1)
            except LexError as e:
                ctx.ask(A_LEX % e)
        if name in SHELLS:
            _run_payload(body, "shell", root, ctx, depth)
        elif name in PWSH:
            _run_payload(body, "pwsh", root, ctx, depth)
        elif name in CODE_INTERP:
            check_code(body, root, ctx)
    for op, w in c.redirs:
        if op == "<<<" and w is not None:
            if name in SHELLS:
                _run_payload(w.text, "shell", root, ctx, depth)
            elif name in CODE_INTERP:
                check_code(w.text, root, ctx)

    if not name:
        return
    if name in ("cd", "pushd", "chdir", "set-location", "sl", "push-location") and nonopt:
        dest = nonopt[0]
        absolute = dest[:1] in "/\\~" or re.match(r"^[A-Za-z]:", dest)
        ctx.cwd = dest if absolute or not ctx.cwd else ctx.cwd.rstrip("/\\") + "/" + dest
        return

    # ---- inline code for interpreters and nested shells
    flags = INTERP_CODE_FLAGS.get(name)
    lowt = [t.lower() for t in texts]
    for k, t in enumerate(texts):
        nxt = texts[k + 1] if k + 1 < len(texts) else None
        if nxt is None:
            break
        if name in SHELLS and re.match(r"^-[a-z]*c[a-z]*$", t):
            _run_payload(nxt, "shell", root, ctx, depth)
            break
        if name in PWSH:
            lt = lowt[k]
            if _ps_encoded_flag(lt):
                ctx.ask(A_ENC)
                break
            if _ps_command_flag(lt):
                _run_payload(" ".join(texts[k + 1:]), "pwsh", root, ctx, depth)
                break
        if name in ("perl", "ruby") and re.match(r"^-[a-zA-Z]*[eE]$", t):
            check_code(nxt, root, ctx)
        elif flags and t in flags:
            check_code(nxt, root, ctx)
    if name in PWSH and nonopt and not any(_ps_command_flag(lt) or _ps_encoded_flag(lt) or lt in ("-file", "-f")
                                           for lt in lowt):
        first = nonopt[0]
        if not first.lower().endswith(".ps1"):
            _run_payload(" ".join(texts[texts.index(first):]), "pwsh", root, ctx, depth)
    if name == "cmd":
        for k, t in enumerate(lowt):
            if t in ("/c", "/k", "/r"):
                _run_payload(" ".join(texts[k + 1:]), "pwsh", root, ctx, depth)  # backslash stays literal
                break
    if name == "eval" and texts:
        _run_payload(" ".join(texts), "pwsh" if ps else "shell", root, ctx, depth)
    if name in ("iex", "invoke-expression") and texts:
        _run_payload(" ".join(t for t in texts if t.lower() != "-command"), "pwsh", root, ctx, depth)
    if name in ("start-process", "saps") or (name == "start" and ps):
        _start_process(args, root, ctx, depth)
    # .NET file methods on pipeline objects: Get-ChildItem config | % { $_.Delete() }
    if ps and any(re.search(r"\.(?:Delete|MoveTo|Replace|Encrypt)\s*\(", w.text, re.I) for w in argv) \
            and _names_protected(ctx.text, root):
        ctx.ask(A_PIPE)

    # ---- destructive commands whose targets come from a pipe
    if "xargs" in via and (name in DESTRUCTIVE or any(_cmd_name(t) in DESTRUCTIVE for t in texts)):
        ctx.ask(A_PIPE)
    if c.piped and not nonopt and name in (REMOVERS | MOVERS | WRITERS | COPIERS) \
            and name not in ("tee", "tee-object"):
        ctx.ask(A_PIPE)
    # Get-ChildItem | Where-Object { $_.Name -like '.env*' } | Get-Content: the filter is data, the read is not
    if c.piped and not nonopt and name in ("get-content", "gc", "cat", "type", "select-string", "sls") \
            and (_mentions_env(ctx.text) or _env_glob_ambiguous(ctx.text)):
        ctx.ask(A_ENVGLOB % "pipeline")

    # ---- direct writers
    ctx.sub_cwd = env_dir
    if name == "git":
        rest = texts[sk + 1:]
        if cdir:  # git -C dir rm x: paths are relative to dir (for this command only)
            ctx.sub_cwd = cdir
        ops = [t for t in rest if not _is_opt(t)]
        if sub in ("checkout", "restore"):
            staged_only = sub == "restore" and ("--staged" in rest or "-S" in rest) \
                and not ("--worktree" in rest or "-W" in rest)
            if not staged_only:
                for t in ops:
                    judge(ctx, t, root, "prot", "write")
        elif sub == "rm" and "--cached" not in rest:
            for t in ops:
                judge(ctx, t, root, "prot", "remove")
                judge(ctx, t, root, "kill", "remove")
        elif sub == "mv":
            srcs, dest = _dest_and_sources(rest)
            for t in srcs:
                judge(ctx, t, root, "prot", "remove")
                judge(ctx, t, root, "kill", "remove")
            if dest:
                judge(ctx, dest, root, "prot", "write")
        return
    if _ps_style(name, ps) and name in (REMOVERS | MOVERS | WRITERS | COPIERS):
        targets, dest, _d = _ps_roles(name, args)
        for t in targets:
            if name in REMOVERS or name in MOVERS:
                judge(ctx, t, root, "prot", "remove")
                judge(ctx, t, root, "kill", "remove")
            elif name in WRITERS:
                judge(ctx, t, root, "prot", "write")
        if dest:
            judge(ctx, dest, root, "prot", "write")
        return
    if name == "expand-archive" or (name == "unzip") or (name in ("tar", "bsdtar")):
        _check_extract(name, args, texts, root, ctx)
    if name in REMOVERS:
        for t in nonopt:
            judge(ctx, t, root, "prot", "remove")
            judge(ctx, t, root, "kill", "remove")
    if name in MOVERS:
        srcs, dest = _dest_and_sources(texts)
        if name in ("rename-item", "ren", "rni") and dest is not None and not srcs:
            srcs = [dest]
        for t in srcs:
            judge(ctx, t, root, "prot", "remove")
            judge(ctx, t, root, "kill", "remove")
        if dest:
            judge(ctx, dest, root, "prot", "write")
    if name in WRITERS:  # bash writers (tee, touch, truncate, patch): every operand is a file
        for t in nonopt:
            judge(ctx, t, root, "prot", "write")
    if name in COPIERS:
        srcs, dest = _dest_and_sources(texts)
        if name == "robocopy" and len(nonopt) >= 2:
            dest = nonopt[1]
        if name == "ln":
            for t in srcs + ([dest] if dest else []):
                judge(ctx, t, root, "prot", "write")
        elif dest:
            judge(ctx, dest, root, "prot", "write")
    if name == "sed" and any(re.match(r"^-[a-zA-Z]*i", t) or t.startswith("--in-place") for t in texts
                             if t.startswith("-")):
        for t in _script_files(texts, {"-e", "-f", "--expression", "--file", "-l"}):
            judge(ctx, t, root, "prot", "write")
    if name in ("perl", "ruby") and any(re.match(r"^-[a-zA-Z]*i", t) for t in texts):
        for t in _script_files(texts, {"-e", "-E"}):
            judge(ctx, t, root, "prot", "write")
    if name in ("awk", "gawk") and "inplace" in texts:
        for t in [x for x in nonopt if x != "inplace"][1:]:
            judge(ctx, t, root, "prot", "write")
    if name == "dd":
        for t in texts:
            if t.lower().startswith("of="):
                judge(ctx, t[3:], root, "prot", "write")
    if name == "find":
        _check_find(texts, root, ctx)


def _check_extract(name, args, texts, root, ctx):
    """Archive extraction into a directory that holds protected files (tar -C, unzip -d, Expand-Archive)."""
    dest = None
    if name == "expand-archive":
        named, pos = _ps_params(args)
        dests = [v for p, _i, v in named if p in PS_DESTS and v is not None]
        dest = dests[0] if dests else (pos[1][1] if len(pos) > 1 else None)
    else:
        flag = "-C" if name != "unzip" else "-d"
        for k, t in enumerate(texts):
            if t == flag and k + 1 < len(texts):
                dest = texts[k + 1]
            elif t.startswith("--directory="):
                dest = t.split("=", 1)[1]
    if dest:
        judge(ctx, dest, root, "prot", "write")


def _start_process(args, root, ctx, depth):
    """Start-Process <shell> -ArgumentList '-c','...': check the nested command."""
    named, pos = _ps_params(args)
    pos_texts = [v for _i, v in pos]
    named_files = [v for p, _i, v in named if p in PS_PATHS and v is not None]
    files = named_files or pos_texts[:1]
    if not files:
        return
    prog = _cmd_name(files[0])
    lists = [v for p, _i, v in named if p == "argumentlist" and v is not None]
    if not lists:
        lists = pos_texts if named_files else pos_texts[1:]
    if prog not in PWSH | SHELLS | {"cmd"} or not lists:
        return
    parts = [p.strip() for p in ",".join(lists).split(",") if p.strip()]
    for k, p in enumerate(parts):
        lp = p.lower()
        if (prog in PWSH and (_ps_command_flag(lp) or _ps_encoded_flag(lp))) or \
                (prog in SHELLS and re.match(r"^-[a-z]*c[a-z]*$", p)) or (prog == "cmd" and lp in ("/c", "/k")):
            if prog in PWSH and _ps_encoded_flag(lp):
                ctx.ask(A_ENC)
                return
            _run_payload(" ".join(parts[k + 1:]), "shell" if prog in SHELLS else "pwsh", root, ctx, depth)
            return
    if prog in PWSH:
        _run_payload(" ".join(parts), "pwsh", root, ctx, depth)


def _names_protected(text, root):
    """True when a pipeline text names a protected path, the kill switch, or a directory holding them."""
    for piece in re.split(r"[\s\"'|;(){}=,]+", text):
        if not piece or "$" in piece or piece.startswith("-"):
            continue
        for kind in ("prot", "kill"):
            if path_level(piece, root, kind, "remove") in ("deny", "ask"):
                return True
    return False


def _check_find(texts, root, ctx):
    execs = [texts[k + 1] for k, t in enumerate(texts)
             if t in ("-exec", "-execdir", "-ok", "-okdir") and k + 1 < len(texts)]
    destructive = "-delete" in texts or any(_cmd_name(x) in DESTRUCTIVE for x in execs)
    if not destructive:
        return
    roots = []
    for t in texts:
        if t.startswith("-") or t in ("(", "!", ")"):
            break
        roots.append(t)
    roots = roots or ["."]
    names = [texts[k + 1].lower() for k, t in enumerate(texts)
             if t in ("-name", "-iname", "-path", "-ipath", "-wholename", "-iwholename") and k + 1 < len(texts)]
    removing = "-delete" in texts or any(_cmd_name(x) in REMOVERS | MOVERS for x in execs)
    for r in roots:
        for kind in ("prot", "kill"):
            if kind == "kill" and not removing:
                continue
            level = path_level(r, root, kind, "write")
            if level == "deny":
                deny(R_KILL if kind == "kill" else R_PROT)
            if level != "ask":
                continue
            if not names:
                ctx.ask(A_FIND % r)
                continue
            for pat in names:
                base = pat.replace("\\", "/").rstrip("/").split("/")[-1]
                for s in _samples(kind):
                    sb = s.split("/")[-1]
                    if not any(ch in base for ch in GLOB_CHARS) and base == sb:
                        deny(R_KILL if kind == "kill" else R_PROT)
                    if fnmatch.fnmatchcase(sb, base):
                        ctx.ask(A_FIND % r)


# ---- secret scan on commit ----------------------------------------------------------------------

def _git(root, args):
    try:
        proc = subprocess.run(["git", "-c", "core.quotepath=false"] + args, cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
        if proc.returncode != 0:
            return None
        return proc.stdout.decode("utf-8", errors="replace")
    except Exception:
        return None


def _scan_diff(text):
    """Return {file: set(pattern names)} for added lines in a unified diff.

    `+++ ` is a file header only inside a header block (before the first @@ of a file) and right after
    a `--- ` line; elsewhere it is an added line whose content starts with `++ `.
    """
    hits = {}
    current = "(알 수 없음)"
    in_header, prev_minus = True, False
    for line in text.splitlines():
        if line.startswith("diff --git "):
            in_header, prev_minus = True, False
            continue
        if in_header and prev_minus and line.startswith("+++ "):
            name = line[4:].strip()
            current = name[2:] if name.startswith("b/") else name
            prev_minus = False
            continue
        if line.startswith("@@"):
            in_header, prev_minus = False, False
            continue
        prev_minus = in_header and line.startswith("--- ")
        if in_header and not line.startswith("+"):
            continue
        if line.startswith("+"):
            for n in _common.find_secrets(line[1:]):
                hits.setdefault(current, set()).add(n)
    return hits


def _scan_untracked(root):
    hits = {}
    listing = _git(root, ["ls-files", "--others", "--exclude-standard", "-z"])
    if not listing:
        return hits
    for name in listing.split("\0"):
        if not name:
            continue
        path = os.path.join(root, name)
        try:
            if os.path.getsize(path) > MAX_FILE_BYTES:
                continue
            with open(path, "rb") as f:
                text = f.read().decode("utf-8")
        except Exception:
            continue
        for n in _common.find_secrets(text):
            hits.setdefault(name, set()).add(n)
    return hits


def _secret_check(repo, has_add, commit_all):
    hits = {}
    staged = _git(repo, ["diff", "--cached", "-U0"])
    if staged:
        hits.update(_scan_diff(staged))
    if has_add or commit_all:
        unstaged = _git(repo, ["diff", "-U0"])
        if unstaged:
            for k, v in _scan_diff(unstaged).items():
                hits.setdefault(k, set()).update(v)
    if has_add:
        for k, v in _scan_untracked(repo).items():
            hits.setdefault(k, set()).update(v)
    return hits


def main():
    event = _common.read_event()
    tool_input = event.get("tool_input")
    tool = event.get("tool_name")
    if not isinstance(tool_input, dict) or tool not in ("Bash", "PowerShell"):
        return 0
    cmd = tool_input.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        return 0
    root = _common.project_root(event)
    ctx = Ctx(cmd)
    try:
        check_command_text(cmd, root, tool == "PowerShell", ctx)
    except Verdict as v:
        _common.emit_pre("deny", v.reason)
        return 0

    commits = sorted({(cdir, ca) for sub, cdir, ca in ctx.git if sub == "commit"})
    if commits:
        has_add = any(sub == "add" for sub, _d, _a in ctx.git)
        hits = {}
        for cdir, commit_all in commits:
            repo = os.path.join(root, cdir) if cdir else root
            for k, v in _secret_check(repo, has_add, commit_all).items():
                hits.setdefault(k, set()).update(v)
        if hits:
            detail = "; ".join("%s (%s)" % (f, ", ".join(sorted(n))) for f, n in sorted(hits.items()))
            _common.emit_pre("deny", "커밋에 비밀정보로 보이는 값이 포함되어 있습니다: %s. "
                             "`.env`/GitHub Secrets로 옮긴 뒤 다시 시도하세요." % detail)
            return 0
    if ctx.asks:
        _common.emit_pre("ask", " / ".join(ctx.asks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
