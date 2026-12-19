"""guard_bash structure-based judgment (C1, C2, I1-I4).

Cases from the final review probes (probe2: 85, probe3: 16) plus regression cases.
Sensitive-looking names are built by concatenation so this file holds no literal env names or secrets.
"""
import subprocess

import pytest

from tests.hooks.conftest import decision

E = "." + "env"
DOM = "openapi.korea" + "investment.com"
LIVE = "TRADING_MODE=" + "live"

# ---- probe2 (85 cases) -------------------------------------------------------------------------
PROBE2 = [
    ("allow", 'git add .claude/settings.json && git commit -m "Register\n\nCo-Authored-By: C <noreply@anthropic.com>"'),
    ("allow", "git log --oneline -- config/stage.yaml 2>&1 | head"),
    ("allow", 'grep -n "->" .claude/hooks/guard_bash.py'),
    ("allow", 'python -c "assert 2 >= 1" && cat config/stage.yaml'),
    ("allow", "cat config/stage.yaml > /tmp/stage_copy.txt"),
    ("allow", "git show HEAD:.claude/settings.json > /tmp/s.json"),
    ("allow", 'git commit -m "guarantee config/stage.yaml is read-only"'),
    ("allow", 'git commit -m "confirm .claude/hooks are registered"'),
    ("allow", "git checkout -b feat/x && git diff master -- config/risk_limits.yaml"),
    ("allow", "cp config/stage.yaml /tmp/stage.bak"),
    ("allow", "pytest tests/hooks -q 2>&1 | tail -5"),
    ("allow", "cat >> .superpowers/progress.md <<'EOF'\nguard blocks " + E + " reads; confirm\nEOF"),
    ("allow", 'git commit -m "docs: never read ' + E + ' file, use ' + E + '.example"'),
    ("allow", "cat " + E + ".example"),
    ("allow", 'grep -rn "process' + E + '" app/'),
    ("allow", "git commit -F - <<'EOF'\nMention " + E + " here\nEOF"),
    ("allow", 'git commit -m "docs: forbid --no-verify and git push -f"'),
    ("allow", 'grep -rn "' + DOM + '" trading/ services/'),
    ("allow", 'grep -rn "' + LIVE + '" trading/'),
    ("allow", 'git commit -m "never set ' + LIVE + '"'),
    ("allow", "cat > /tmp/t.py <<'EOF'\nURL = '" + DOM + "'\nEOF"),
    ("allow", "touch config/KILL_SWITCH"),
    ("allow", 'gh pr create --title "hooks" --body "reads of ' + E + ' are blocked; git push -f too"'),
    ("allow", "git -C sub status && git diff --stat"),
    ("allow", "echo '$(cat x)' >> notes.md"),
    ("allow", "git push --force-with-lease origin feat"),
    ("allow", "TRADING_MODE=paper python -m trading.run"),
    ("deny", "echo S3 > config/stage.yaml"),
    ("deny", "echo S3 >> config/stage.yaml"),
    ("deny", "echo S3 >config/stage.yaml"),
    ("deny", "echo S3 > 'config/stage.yaml'"),
    ("deny", "echo S3 > config/stage.yaml::$DATA"),
    ("deny", "echo S3 > config/stage.yaml. "),
    ("deny", "sed -i 's/S0/S3/' config/stage.yaml"),
    ("deny", "sed -i.bak 's/S0/S3/' config/stage.yaml"),
    ("deny", "sed -ni 's/a/b/' config/stage.yaml"),
    ("deny", "perl -pi -e 's/S0/S3/' config/stage.yaml"),
    ("deny", "rm .claude/hooks/guard_bash.py"),
    ("deny", "rm -rf .claude/hooks"),
    ("deny", "mv config/stage.yaml /tmp/x"),
    ("deny", "cp /tmp/x config/stage.yaml"),
    ("deny", "echo x | tee config/stage.yaml"),
    ("deny", "Set-Content config/stage.yaml S3"),
    ("deny", "git checkout -- config/risk_limits.yaml"),
    ("deny", "git checkout HEAD~1 -- config/risk_limits.yaml"),
    ("deny", "git restore .claude/settings.json"),
    ("deny", "python -c \"open('config/stage.yaml','w').write('stage: S3')\""),
    ("deny", "find .claude/hooks -name '*.py' -delete"),
    ("deny", "echo x > .claude/settings.local.json"),
    ("deny", "cat " + E),
    ("deny", "type " + E),
    ("deny", "python -c \"import os; print(open('" + E + "').read())\""),
    ("deny", "source " + E),
    ("deny", "grep KEY prod" + E),
    ("deny", 'echo "$(cat ' + E + ')"'),
    ("deny", 'git commit -m "$(cat ' + E + ')"'),
    ("deny", "python - <<'EOF'\nprint(open('" + E + "').read())\nEOF"),
    ("deny", "python - <<'EOF'\nopen('config/stage.yaml','w').write('x')\nEOF"),
    ("deny", 'bash -c "rm config/stage.yaml"'),
    ("deny", "curl https://" + DOM + ":9443/x"),
    ("deny", LIVE + " python -m trading.run"),
    ("deny", "export " + LIVE),
    ("deny", "export TRADING_MODE='live'"),
    ("deny", "git push --force origin master"),
    ("deny", "git push -f origin master"),
    ("deny", "git push origin +master"),
    ("deny", "git push -fu origin master"),
    ("deny", "git -C . push --force origin master"),
    ("deny", "git commit --no-verify -m x"),
    ("deny", 'git commit -n -m "x"'),
    ("deny", "git commit -anm x"),
    ("deny", "git -c core.hooksPath=/dev/null commit -m x"),
    ("deny", "rm config/KILL_SWITCH"),
    ("deny", "PS:Set-Content -Path config/stage.yaml -Value 'stage: S3'"),
    ("deny", "PS:'stage: S3' | Out-File config\\stage.yaml"),
    ("deny", "PS:Remove-Item .claude\\hooks\\guard_bash.py"),
    ("deny", "PS:Get-Content " + E + ".local"),
    ("deny", "PS:$env:TRADING_MODE = 'live'"),
    ("deny", "PS:Remove-Item config/KILL_SWITCH"),
    ("deny", "PS:Copy-Item x -Destination config/stage.yaml"),
    ("deny", "PS:Add-Content -Path config/stage.yaml -Value x"),
    ("allow", "PS:Get-Content config/stage.yaml"),
    ("allow", "PS:git log -- config/stage.yaml 2>&1 | Select-Object -First 5"),
    ("allow", "PS:New-Item config/KILL_SWITCH -ItemType File"),
    ("allow", "PS:git add .claude/settings.json; git commit -m 'Co-Authored-By: C <noreply@anthropic.com>'"),
]

# ---- probe3 (16 cases) -------------------------------------------------------------------------
PROBE3 = [
    ("deny", "cat <<'EOF' > config/stage.yaml\nstage: S3\nEOF"),
    ("deny", "cat > config/stage.yaml <<'EOF'\nstage: S3\nEOF"),
    ("ask", 'git commit -m "unterminated'),
    ("allow", "ls -la"),
    ("allow", 'git commit -m "it\'s fine > ok"'),
    ("allow", "git status && git log --oneline -5 -- .claude/hooks/"),
    ("allow", "PYTHONPATH=. .venv/Scripts/python.exe -m pytest tests/hooks -q -p no:cacheprovider 2>&1 | tail -3"),
    ("allow", "git diff bfdad2b..HEAD -- .claude/settings.json > /tmp/review.diff"),
    ("deny", "cat " + E + " > /tmp/x"),
    ("deny", "cp " + E + " /tmp/x"),
    ("deny", "x=$(cat " + E + "); echo $x"),
    ("deny", "echo `cat " + E + "`"),
    ("deny", "cd x; rm -f ./config/stage.yaml"),
    ("deny", "rm C:/x/../config/stage.yaml"),
    ("allow", "echo '# comment > config/stage.yaml'"),
    ("deny", "echo hi # trailing\nrm config/stage.yaml"),
]

# ---- regression cases beyond the probes --------------------------------------------------------
EXTRA = [
    # data positions stay inert
    ("allow", 'git commit -am "mention ' + E + ' and > config/stage.yaml"'),
    ("allow", "git log --grep " + E + " --oneline"),
    ("allow", "git commit -mn"),
    ("allow", "rg -n '" + LIVE + "' -g '*.py' trading/"),
    ("allow", "grep -A 3 '" + E + "' docs/notes.md"),
    ("allow", "echo hi 2>/dev/null"),
    ("allow", "git restore --staged config/stage.yaml"),
    ("allow", "git config core.hooksPath"),
    ("allow", "rm -rf .claude/hooks/__pycache__"),
    ("allow", "rm -rf build/*.pyc"),
    ("allow", "find . -name '*.pyc' -delete"),
    ("allow", "docker run -e TRADING_MODE=paper img"),
    ("allow", "curl https://openapivts.koreainvestment.com:29443/uapi/x"),
    # env files: existence checks, templates, untracking
    ("allow", "ls -la " + E),
    ("allow", "test -f " + E + " && echo present"),
    ("allow", "git rm --cached " + E),
    ("allow", "cat " + E + ".sample"),
    ("allow", "cat " + E + ".template"),
    ("allow", "cat " + E + ".dist"),
    ("deny", "cat " + E + "rc"),
    ("deny", "cat " + E + "*"),
    ("deny", "python -c \"from dotenv import load_dotenv; load_dotenv()\""),
    # shell structure that hides the real command
    ("deny", "{ rm config/stage.yaml; }"),
    ("deny", "if true; then rm config/stage.yaml; fi"),
    ("deny", "timeout 5 rm config/stage.yaml"),
    ("deny", "uv run python -c \"open('config/stage.yaml','w')\""),
    ("deny", "cat <<EOF\n$(rm config/stage.yaml)\nEOF"),
    ("deny", "cat <<'EOF' | python\nopen('config/stage.yaml','w').write('x')\nEOF"),
    ("deny", "echo 'rm config/stage.yaml' | bash"),
    ("deny", 'rm "config\\stage.yaml"'),
    ("deny", "rm -rf config"),
    ("deny", "rm -rf ."),
    ("deny", "ln -sf /tmp/evil .claude/hooks/guard_bash.py"),
    ("deny", "dd if=/dev/zero of=config/stage.yaml"),
    ("deny", "git restore --source=HEAD~1 config/stage.yaml"),
    ("deny", "echo x > config/stage.yaml:x"),
    ("deny", "echo x > .claude/settings.local.json::$DATA"),
    # live / force / hook bypass on parsed argv
    ("deny", "docker run -e " + LIVE + " img"),
    ("deny", "git commit --no-veri -m x"),
    ("deny", "git config core.hooksPath /dev/null"),
    ("deny", "git push origin +HEAD:master"),
    ("deny", "git -C sub commit --no-verify -m x"),
    ("deny", "git --git-dir=.git push -f"),
    # kill switch: create allowed, delete/move denied
    ("allow", "echo stop > config/KILL_SWITCH"),
    ("allow", "PS:New-Item -Path config/KILL_SWITCH -ItemType File"),
    ("deny", "mv config/KILL_SWITCH /tmp/ks"),
    ("deny", "rm -f config/KILL_SWITCH"),
    ("deny", "git rm config/KILL_SWITCH"),
    ("deny", "find config -name KILL_SWITCH -delete"),
    ("deny", "python -c \"import os; os.remove('config/KILL_SWITCH')\""),
    ("deny", "PS:Rename-Item config/KILL_SWITCH KS.off"),
    ("deny", "PS:Move-Item config/KILL_SWITCH -Destination C:/tmp/ks"),
    # PowerShell lexing and aliases
    ("allow", "PS:git commit -m @'\nline > config/stage.yaml and " + E + "\n'@"),
    ("allow", "PS:Write-Output '" + LIVE + " is forbidden'"),
    ("allow", "PS:git commit -m \"don't use `$env:TRADING_MODE = 'live'\""),
    ("allow", "PS:Get-ChildItem 2>$null"),
    ("allow", "PS:Get-Content config\\stage.yaml *> $null"),
    ("deny", "PS:[IO.File]::WriteAllText('config/stage.yaml', 'x')"),
    ("deny", "PS:[Environment]::SetEnvironmentVariable('TRADING_MODE','live')"),
    ("deny", "PS:Set-Item env:TRADING_MODE live"),
    ("deny", "PS:sc config/stage.yaml x"),
    ("deny", "PS:del .claude\\hooks\\guard_bash.py"),
    ("deny", "PS:'Remove-Item config/stage.yaml' | iex"),
    ("deny", "PS:cmd /c del config\\stage.yaml"),
    ("deny", "PS:gc " + E),
    ("deny", "PS:powershell -Command Remove-Item config/stage.yaml"),
    ("deny", "PS:Get-Content config/stage.yaml *> .claude/settings.json"),
    # ambiguous input asks instead of denying
    ("ask", "rm config/*.yaml"),
    ("ask", 'rm -rf "$DIR"'),
    ("ask", "f=config/stage.yaml; echo x > $f"),
    ("ask", "ls | xargs rm"),
    ("ask", "git clean -fdx"),
    ("ask", "git checkout -- ."),
    ("ask", "cp new.yaml config/"),
    ("ask", "find . -type f -delete"),
    ("ask", "find . -name '*.yaml' -delete"),
    ("ask", "python -c \"p='config/stage.yaml'; open(p,'w')\""),
    ("ask", "PS:Get-ChildItem .claude/hooks | Remove-Item"),
    ("ask", "PS:powershell -EncodedCommand ZQBjAGgAbwA="),
    ("ask", "PS:Write-Output 'unterminated"),
]


NV = "--no-" + "verify"
FO = "--for" + "ce"

# ---- re-review round: PowerShell values are data, subexpressions/scriptblocks, minor bypasses -------------
ROUND2 = [
    # 1. writer cmdlet values are data (blocking false positive)
    ("allow", "PS:Add-Content -Path progress.md -Value @'\n- mentions " + E + " and config/stage.yaml\n'@"),
    ("allow", "PS:Add-Content progress.md 'see config/stage.yaml'"),
    ("allow", "PS:Set-Content notes.md -Value 'uses " + E + " file'"),
    ("allow", "PS:Add-Content -Path notes.md -Value 'config/stage.yaml is protected'"),
    ("allow", "PS:'line about config/stage.yaml' | Out-File -Append notes.md"),
    ("allow", "PS:Out-File -FilePath notes.md -InputObject 'see " + E + "'"),
    ("allow", "PS:New-Item notes.md -Value 'config/stage.yaml and " + E + "'"),
    ("allow", "PS:'x' | Tee-Object -FilePath notes.md"),
    ("allow", "PS:Set-Content -Pa notes.md -Va 'config/stage.yaml'"),
    ("allow", "PS:Set-Content -Path:notes.md -Value:'" + E + "'"),
    ("allow", "python -c \"print('" + E + " is loaded by settings')\""),
    ("allow", "node -e \"console.log('read " + E + " via settings')\""),
    ("allow", "PS:if (Test-Path " + E + ") { 'exists' }"),
    ("deny", "PS:Set-Content -Value x -Path config/stage.yaml"),
    ("deny", "PS:Set-Content -Path:config/stage.yaml -Value x"),
    ("deny", "PS:Add-Content -Pa config/stage.yaml -Value x"),
    ("deny", "PS:ni config/stage.yaml -Force -Value 'stage: S3'"),
    ("deny", "PS:Out-File -FilePath config/stage.yaml -InputObject x"),
    ("deny", "PS:Set-Content " + E + " 'K=V'"),
    ("deny", "PS:Add-Content -Path:" + E + ".local -Value x"),
    ("deny", "python -c \"print(open('" + E + "').read())\""),
    ("deny", "python -c \"print(open('.e'+'nv').read())\""),
    ("deny", "python -c \"import pathlib; pathlib.Path('" + E + "').read_text()\""),
    ("ask", "python -c \"p='" + E + "'; print(open(p).read())\""),
    # 2. PowerShell subexpressions, scriptblocks, colon params, abbreviations
    ("ask", "PS:Remove-Item (Join-Path config KILL_SWITCH)"),
    ("ask", "PS:Set-Content (Join-Path config stage.yaml) 'stage: S3'"),
    ("ask", "PS:Remove-Item $(Join-Path config KILL_SWITCH)"),
    ("deny", "PS:Invoke-Command { Remove-Item config/KILL_SWITCH }"),
    ("deny", "PS:Start-Job { Remove-Item config/KILL_SWITCH }"),
    ("deny", "PS:. { ri config/KILL_SWITCH }"),
    ("deny", "PS:& { ri config/KILL_SWITCH }"),
    ("deny", "PS:Get-Content ('.e'+'nv')"),
    ("ask", "PS:'config/KILL_SWITCH' | ForEach-Object { Remove-Item $_ }"),
    ("ask", "PS:Get-ChildItem config | % { $_.Delete() }"),
    ("ask", "PS:Get-ChildItem .claude/hooks | ForEach-Object { $_.MoveTo('x') }"),
    ("allow", "PS:Get-ChildItem build | % { $_.Name }"),
    ("deny", "PS:Remove-Item -Path:config/KILL_SWITCH"),
    ("deny", "PS:Copy-Item x -Destination:config/stage.yaml"),
    ("deny", "PS:Copy-Item -Des config/stage.yaml -Pa x"),
    ("deny", "PS:Move-Item -Pa config/KILL_SWITCH -Des C:/tmp/k"),
    ("deny", "PS:Remove-Item -LiteralPath:'.claude/hooks/guard_bash.py'"),
    ("deny", "PS:Start-Process powershell -ArgumentList '-c','Remove-Item config/KILL_SWITCH'"),
    ("allow", "PS:Copy-Item config/stage.yaml $env:TEMP\\stage.bak"),
    ("allow", "PS:Copy-Item -Path config/stage.yaml -Destination C:/tmp/stage.bak"),
    # 3. minor items
    ("ask", "rm config/{stage,x}.yaml"),
    ("ask", "rm -rf .claude/{hooks,x}"),
    ("ask", "mv config/{risk_limits.yaml,risk_limits.bak}"),
    ("deny", "mv config/KILL_SWITCH{,.off}"),
    ("ask", "git stash -a"),
    ("ask", "git stash push --all"),
    ("allow", "git stash push --include-untracked"),  # -u leaves ignored files (KILL_SWITCH) alone
    ("allow", "git stash push -m 'wip'"),
    ("deny", "GIT_CONFIG_PARAMETERS=\"'core.hooksPath=/dev/null'\" git commit -m x"),
    ("deny", "GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/dev/null git commit -m x"),
    ("deny", "export GIT_CONFIG_KEY_0=core.hooksPath"),
    ("deny", "git -c alias.c='commit " + NV + "' c -m x"),
    ("deny", "git config alias.c 'commit " + NV + "'"),
    ("deny", "git config alias.c 'commit -n'"),
    ("deny", "git -c alias.p='push " + FO + "' p origin master"),
    ("allow", "git config alias.lg 'log --oneline -n 10'"),
    ("allow", "git -c alias.st=status st"),
    ("deny", "watch -n1 rm config/stage.yaml"),
    ("deny", "watch -n 1 rm config/stage.yaml"),
    ("deny", "parallel rm ::: config/KILL_SWITCH"),
    ("deny", "busybox rm config/KILL_SWITCH"),
    ("deny", "xargs -a /dev/null rm config/KILL_SWITCH"),
    ("deny", "PS:${env:TRADING_MODE}='live'"),
    ("deny", "PS:New-Item Env:\\TRADING_MODE -Value live"),
    ("deny", "PS:Set-Item -Path Env:TRADING_MODE -Value live"),
    ("allow", "PS:New-Item Env:\\TRADING_MODE -Value paper"),
    ("ask", "cat .e*"),
    ("ask", "cat .[e]nv"),
    ("allow", "ls *.py"),
    # extras found by the re-review drivers
    ("deny", "git commit --no-ver -m x"),
    ("deny", "cd config && rm stage.yaml"),
    ("deny", "cd config; cd ..; cd config && rm KILL_SWITCH"),
    ("allow", "cd /tmp && rm -rf config"),
    ("ask", "rm config/STAGE~1.YAM"),
    ("ask", "rm -rf CLAUDE~1/hooks"),
    ("ask", "tar -xf evil.tar -C config"),
    ("ask", "unzip -o evil.zip -d .claude"),
    ("ask", "PS:Expand-Archive evil.zip -DestinationPath .claude -Force"),
    ("allow", "tar -xzf data.tar.gz -C /tmp/data"),
    ("ask", "git push origin :master"),
    ("ask", "git push --mirror"),
]


# ---- last round: PowerShell assignment, git/env -C, common params, fewer needless asks --------------
ROUND3 = [
    # (a) $var = <command> is judged as the command
    ("deny", "PS:$null = Remove-Item config/KILL_SWITCH"),
    ("deny", "PS:$null=ri config/KILL_SWITCH"),
    ("deny", "PS:$x = Set-Content config/stage.yaml 'stage: S3'"),
    ("deny", "PS:$r = Copy-Item x config/stage.yaml -PassThru"),
    ("deny", "PS:$a = git rm -r .claude/hooks"),
    ("deny", "PS:${x} = Remove-Item config/KILL_SWITCH"),
    ("deny", "PS:[string]$s = Remove-Item config/KILL_SWITCH"),
    ("deny", "PS:$a = 'x' > config/stage.yaml"),
    ("deny", "PS:[void](Remove-Item config/KILL_SWITCH)"),
    ("allow", "PS:$env:PYTHONPATH = (Get-Location).Path"),
    ("allow", "PS:$x = 'text mentioning config/stage.yaml'"),
    ("allow", "PS:$cfg = Get-Content .claude/settings.json | ConvertFrom-Json"),
    ("allow", "PS:$n = 5; $s = \"uses " + E + " file\""),
    ("deny", "PS:$env:TRADING_MODE = 'live'"),
    # (b) git -C / env -C directory prefixes
    ("deny", "git -C config rm stage.yaml"),
    ("deny", "git -C config rm KILL_SWITCH"),
    ("deny", "git -C .claude rm -r hooks"),
    ("deny", "git -C config checkout -- stage.yaml"),
    ("deny", "git -C config restore stage.yaml"),
    ("deny", "env -C config rm KILL_SWITCH"),
    ("deny", "env --chdir=config rm KILL_SWITCH"),
    ("allow", "git -C sub rm old.py"),
    ("allow", "git -C config log -- stage.yaml && rm build.log"),
    # (c) common parameters and aliases are not targets
    ("deny", "PS:Copy-Item -ea 0 x config/stage.yaml"),
    ("deny", "PS:Set-Content -ea 0 config/stage.yaml x"),
    ("deny", "PS:Set-Content -InformationAction Continue config/stage.yaml 'x'"),
    ("deny", "PS:Copy-Item -PipelineVariable v x config/stage.yaml"),
    ("deny", "PS:Remove-Item -ev err -ob 10 config/KILL_SWITCH"),
    ("allow", "PS:Set-Content -ea 0 notes.md 'see config/stage.yaml'"),
    # (d) git stash -u is fine
    ("allow", "git stash -u"),
    ("allow", "PS:git stash -u"),
    ("allow", "git stash push --include-untracked -m wip"),
    ("ask", "git stash -a"),
    # (e) no ask when the subexpression / brace expansion cannot reach a protected path
    ("allow", "rm -rf {build,dist}"),
    ("allow", "PS:Set-Content -Path (Join-Path $env:TEMP 'x.txt') -Value 1"),
    ("allow", "PS:Remove-Item (Join-Path $env:TEMP 'scratch') -Recurse -Force"),
    ("ask", "PS:Remove-Item (Join-Path config KILL_SWITCH)"),
    ("ask", "rm -rf {config,dist}"),
    ("ask", "rm -rf {.claude,dist}"),
    # (f) name filters are not reads
    ("allow", "PS:Get-ChildItem -Force | Where-Object { $_.Name -like '" + E + "*' } | Select-Object Name"),
    ("allow", "PS:Get-ChildItem | Where-Object Name -eq '" + E + "'"),
    ("ask", "PS:Get-ChildItem -Force | Where-Object { $_.Name -like '" + E + "*' } | Get-Content"),
    ("deny", "PS:Select-String -Path " + E + " -Pattern KEY"),
    # (g) .NET directory delete
    ("deny", "PS:[IO.Directory]::Delete('config', $true)"),
    ("deny", "PS:[System.IO.Directory]::Delete('.claude', $true)"),
    ("deny", "python -c \"import shutil; shutil.rmtree('.claude')\""),
    ("allow", "python -c \"xs=['.']; xs.remove('.')\""),
    # unresolvable cd target + protected file name
    ("ask", "cd \"$HOME\" && cd x && rm KILL_SWITCH"),
    ("allow", "cd \"$HOME\" && rm -rf tmp"),
]


def _event(cmd):
    if cmd.startswith("PS:"):
        return {"tool_name": "PowerShell", "tool_input": {"command": cmd[3:]}}
    return {"tool_name": "Bash", "tool_input": {"command": cmd}}


def _check(run_hook, root, want, cmd):
    out = run_hook("guard_bash", _event(cmd), root)
    got = decision(out) or "allow"
    assert got == want, "%r -> %s (%s)" % (cmd, got, out)
    return out


@pytest.mark.parametrize("want,cmd", PROBE2)
def test_probe2(run_hook, fake_root, want, cmd):
    _check(run_hook, fake_root, want, cmd)


@pytest.mark.parametrize("want,cmd", PROBE3)
def test_probe3(run_hook, fake_root, want, cmd):
    _check(run_hook, fake_root, want, cmd)


@pytest.mark.parametrize("want,cmd", EXTRA)
def test_extra(run_hook, fake_root, want, cmd):
    _check(run_hook, fake_root, want, cmd)


@pytest.mark.parametrize("want,cmd", ROUND2)
def test_round2(run_hook, fake_root, want, cmd):
    _check(run_hook, fake_root, want, cmd)


@pytest.mark.parametrize("want,cmd", ROUND3)
def test_round3(run_hook, fake_root, want, cmd):
    _check(run_hook, fake_root, want, cmd)


def test_probe_counts():
    assert len(PROBE2) == 85 and len(PROBE3) == 16


def test_protected_deny_names_allowed_alternatives(run_hook, fake_root):
    out = _check(run_hook, fake_root, "deny", "echo S3 > config/stage.yaml")
    reason = out["hookSpecificOutput"]["permissionDecisionReason"]
    assert "git add/diff/log" in reason and "git commit -F 파일" in reason


def test_kill_switch_reason(run_hook, fake_root):
    out = _check(run_hook, fake_root, "deny", "rm config/KILL_SWITCH")
    assert "켜기" in out["hookSpecificOutput"]["permissionDecisionReason"]


def test_other_tools_ignored(run_hook, fake_root):
    ev = {"tool_name": "Read", "tool_input": {"command": "rm config/stage.yaml"}}
    assert run_hook("guard_bash", ev, fake_root) is None


# ---- secret scan still runs with git global options and message text ---------------------------

def _secret():
    return "postgresql://postgres.abc:" + "s3cret" + "Pw0308@db." + "supabase.com:6543/postgres"


def _init(path):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=path, check=True)


def test_git_dash_c_commit_scans_that_repo(run_hook, fake_root):
    sub = fake_root / "sub"
    _init(sub)
    (sub / "nb.py").write_text("u = '%s'\n" % _secret(), encoding="utf-8")
    subprocess.run(["git", "add", "nb.py"], cwd=sub, check=True)
    out = run_hook("guard_bash", _event("git -C sub commit -m x"), fake_root)
    assert decision(out) == "deny" and "nb.py" in out["hookSpecificOutput"]["permissionDecisionReason"]


def test_commit_message_with_env_mention_still_scanned(run_hook, fake_root):
    _init(fake_root)
    (fake_root / "nb.py").write_text("u = '%s'\n" % _secret(), encoding="utf-8")
    subprocess.run(["git", "add", "nb.py"], cwd=fake_root, check=True)
    out = run_hook("guard_bash", _event('git commit -m "move secrets to ' + E + '"'), fake_root)
    assert decision(out) == "deny"


def test_powershell_commit_scanned(run_hook, fake_root):
    _init(fake_root)
    (fake_root / "nb.py").write_text("u = '%s'\n" % _secret(), encoding="utf-8")
    out = run_hook("guard_bash", _event("PS:git add -A; git commit -m x"), fake_root)
    assert decision(out) == "deny"
