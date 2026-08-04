"""Built-in multi-task coding suite covering everyday agent workloads.

These tasks intentionally span languages and task types beyond pure Python
codegen so the router can learn from a broader coding distribution:
debugging, refactoring, review, tests, docs, SQL, TS/JS, Go, Rust, etc.

MBPP/HumanEval dominate executable Python codegen; this suite rebalances the
catalog toward multi-language and multi-skill coding agent traffic.
"""

from __future__ import annotations

import logging
from pathlib import Path

from switchboard.datasets.schemas import TaskSample

logger = logging.getLogger(__name__)

DEFAULT_CODING_TASKS_OUTPUT_PATH = Path("datasets/raw/coding_tasks/tasks.parquet")


def _task(
    *,
    task_id: str,
    language: str,
    task_type: str,
    prompt: str,
    ground_truth: str | None = None,
    **metadata: object,
) -> TaskSample:
    meta = {"source": "coding_tasks", **metadata}
    return TaskSample(
        task_id=task_id,
        language=language,
        task_type=task_type,
        prompt=prompt,
        ground_truth=ground_truth,
        metadata=meta,
    )


def _python_tasks() -> list[TaskSample]:
    return [
        _task(
            task_id="coding-py-debug-001",
            language="python",
            task_type="debugging",
            prompt=(
                "The following function should return the maximum product of any "
                "two integers in `nums`, but it is buggy. Fix it.\n\n"
                "```python\ndef max_product(nums):\n"
                "    nums.sort()\n    return nums[0] * nums[1]\n```\n"
                "Return only the corrected function."
            ),
            ground_truth="return max(nums[0] * nums[1], nums[-1] * nums[-2])",
            skills=["debugging", "algorithms"],
        ),
        _task(
            task_id="coding-py-debug-002",
            language="python",
            task_type="debugging",
            prompt=(
                "This binary search never terminates on missing values. Fix it.\n\n"
                "```python\ndef binary_search(a, x):\n"
                "    lo, hi = 0, len(a)\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if a[mid] < x:\n            lo = mid\n"
                "        else:\n            hi = mid\n"
                "    return lo\n```"
            ),
            ground_truth="lo = mid + 1",
            skills=["debugging", "algorithms"],
        ),
        _task(
            task_id="coding-py-refactor-001",
            language="python",
            task_type="refactor",
            prompt=(
                "Refactor to idiomatic Python without changing behavior:\n\n"
                "```python\ndef f(a):\n    r = []\n"
                "    for i in range(len(a)):\n"
                "        if a[i] % 2 == 0:\n            r.append(a[i] * a[i])\n"
                "    return r\n```"
            ),
            ground_truth="return [x * x for x in a if x % 2 == 0]",
            skills=["refactor"],
        ),
        _task(
            task_id="coding-py-refactor-002",
            language="python",
            task_type="refactor",
            prompt=(
                "Replace nested try/except pass with clearer error handling:\n\n"
                "```python\ndef load_json(path):\n"
                "    try:\n        import json\n"
                "        with open(path) as f:\n            return json.load(f)\n"
                "    except:\n        return {}\n```"
            ),
            ground_truth="except (OSError, json.JSONDecodeError)",
            skills=["refactor", "errors"],
        ),
        _task(
            task_id="coding-py-testgen-001",
            language="python",
            task_type="test_generation",
            prompt=(
                "Write pytest tests for happy path, empty input, and invalid types:\n\n"
                "```python\ndef mean(values: list[float]) -> float:\n"
                "    if not values:\n        raise ValueError('empty')\n"
                "    return sum(values) / len(values)\n```"
            ),
            ground_truth="pytest.raises(ValueError)",
            skills=["testing"],
        ),
        _task(
            task_id="coding-py-testgen-002",
            language="python",
            task_type="test_generation",
            prompt=(
                "Generate parametrized pytest cases for `is_palindrome(s: str) -> bool` "
                "including unicode and empty string."
            ),
            ground_truth="@pytest.mark.parametrize",
            skills=["testing"],
        ),
        _task(
            task_id="coding-py-review-001",
            language="python",
            task_type="code_review",
            prompt=(
                "Review for security/correctness and propose a safer rewrite:\n\n"
                "```python\ndef run_query(user_input):\n"
                "    q = \"SELECT * FROM users WHERE name = '\" + user_input + \"'\"\n"
                "    return db.execute(q)\n```"
            ),
            ground_truth="parameterized queries",
            skills=["security", "review"],
        ),
        _task(
            task_id="coding-py-review-002",
            language="python",
            task_type="code_review",
            prompt=(
                "Review this Flask endpoint for auth and injection risks:\n\n"
                "```python\n@app.get('/files')\n"
                "def get_file(name: str):\n"
                "    return open('/data/' + name).read()\n```"
            ),
            ground_truth="path traversal",
            skills=["security", "review"],
        ),
        _task(
            task_id="coding-py-explain-001",
            language="python",
            task_type="explanation",
            prompt=(
                "Explain behavior and time complexity:\n\n"
                "```python\ndef two_sum(nums, target):\n"
                "    seen = {}\n    for i, n in enumerate(nums):\n"
                "        if target - n in seen:\n"
                "            return [seen[target - n], i]\n"
                "        seen[n] = i\n```"
            ),
            ground_truth="O(n)",
            skills=["explanation"],
        ),
        _task(
            task_id="coding-py-docs-001",
            language="python",
            task_type="documentation",
            prompt=(
                "Write a Google-style docstring for:\n\n"
                "```python\ndef retry(fn, attempts=3, delay=0.1):\n"
                "    ...\n```"
            ),
            ground_truth="Args:",
            skills=["documentation"],
        ),
        _task(
            task_id="coding-py-arch-001",
            language="python",
            task_type="architecture",
            prompt=(
                "Design a minimal package layout for an LLM router with online serving "
                "and offline training. List directories and one-line responsibilities."
            ),
            ground_truth="separate online serving from offline training",
            skills=["architecture"],
        ),
        _task(
            task_id="coding-py-codegen-001",
            language="python",
            task_type="code_generation",
            prompt=(
                "Implement `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
                "that merges overlapping intervals."
            ),
            ground_truth="sorted(intervals",
            skills=["codegen", "algorithms"],
            test_list=[
                "assert merge_intervals([[1,3],[2,6],[8,10]]) == [[1,6],[8,10]]",
                "assert merge_intervals([]) == []",
            ],
        ),
    ]


def _typescript_tasks() -> list[TaskSample]:
    return [
        _task(
            task_id="coding-ts-codegen-001",
            language="typescript",
            task_type="code_generation",
            prompt=(
                "Write TypeScript `groupBy<T>(items: T[], key: keyof T): Record<string, T[]>`. "
                "Include full types."
            ),
            ground_truth="Record<string, T[]>",
            skills=["typescript", "codegen"],
        ),
        _task(
            task_id="coding-ts-codegen-002",
            language="typescript",
            task_type="code_generation",
            prompt=(
                "Implement a typed `Result<T, E> = { ok: true; value: T } | { ok: false; error: E }` "
                "with helpers `ok` and `err`."
            ),
            ground_truth="ok: true",
            skills=["typescript", "types"],
        ),
        _task(
            task_id="coding-ts-codegen-003",
            language="typescript",
            task_type="code_generation",
            prompt=(
                "Write an async TypeScript function that fetches JSON with timeout using AbortController."
            ),
            ground_truth="AbortController",
            skills=["typescript", "async"],
        ),
        _task(
            task_id="coding-ts-debug-001",
            language="typescript",
            task_type="debugging",
            prompt=(
                "This React effect infinite-loops. Fix it:\n\n"
                "```tsx\nuseEffect(() => { setItems(items.filter(Boolean)); }, [items]);\n```"
            ),
            ground_truth="dependency array",
            skills=["react", "debugging"],
        ),
        _task(
            task_id="coding-ts-debug-002",
            language="typescript",
            task_type="debugging",
            prompt=(
                "Why does this Promise chain swallow errors? Fix it:\n\n"
                "```ts\nfetch(url).then(r => r.json()).then(console.log).catch(() => {});\n```"
            ),
            ground_truth="catch",
            skills=["debugging", "async"],
        ),
        _task(
            task_id="coding-ts-refactor-001",
            language="typescript",
            task_type="refactor",
            prompt=(
                "Refactor callback-style code to async/await:\n\n"
                "```ts\nfunction load(cb) {\n  fs.readFile('a.json', (e, d) => {\n"
                "    if (e) return cb(e);\n    cb(null, JSON.parse(d));\n  });\n}\n```"
            ),
            ground_truth="async",
            skills=["refactor"],
        ),
        _task(
            task_id="coding-ts-testgen-001",
            language="typescript",
            task_type="test_generation",
            prompt=(
                "Write Vitest tests for `export function clamp(n: number, min: number, max: number)`."
            ),
            ground_truth="expect(",
            skills=["testing", "vitest"],
        ),
        _task(
            task_id="coding-ts-review-001",
            language="typescript",
            task_type="code_review",
            prompt=(
                "Review for XSS risks:\n\n"
                "```ts\nelement.innerHTML = userComment;\n```"
            ),
            ground_truth="XSS",
            skills=["security", "review"],
        ),
        _task(
            task_id="coding-ts-explain-001",
            language="typescript",
            task_type="explanation",
            prompt="Explain TypeScript `satisfies` vs type assertion (`as`). Give one example each.",
            ground_truth="satisfies",
            skills=["explanation", "types"],
        ),
        _task(
            task_id="coding-js-codegen-001",
            language="javascript",
            task_type="code_generation",
            prompt=(
                "Write a Node.js function that streams a large file line-by-line without loading it fully."
            ),
            ground_truth="createInterface",
            skills=["nodejs", "streams"],
        ),
        _task(
            task_id="coding-js-debug-001",
            language="javascript",
            task_type="debugging",
            prompt=(
                "Fix the race: both awaits mutate the same object.\n\n"
                "```js\nasync function run() {\n  await a();\n  await b();\n}\n``` "
                "Assume a/b both write `state.count++` concurrently when parallelized with Promise.all."
            ),
            ground_truth="race",
            skills=["debugging", "concurrency"],
        ),
    ]


def _go_tasks() -> list[TaskSample]:
    return [
        _task(
            task_id="coding-go-codegen-001",
            language="go",
            task_type="code_generation",
            prompt=(
                "Write Go `func Dedup(values []string) []string` preserving first-seen order."
            ),
            ground_truth="map[string]bool",
            skills=["go", "codegen"],
        ),
        _task(
            task_id="coding-go-codegen-002",
            language="go",
            task_type="code_generation",
            prompt=(
                "Implement a thread-safe in-memory TTL cache in Go with Get/Set and background eviction."
            ),
            ground_truth="sync.Mutex",
            skills=["go", "concurrency"],
        ),
        _task(
            task_id="coding-go-codegen-003",
            language="go",
            task_type="code_generation",
            prompt="Write an HTTP middleware in Go that logs method, path, and latency.",
            ground_truth="http.Handler",
            skills=["go", "http"],
        ),
        _task(
            task_id="coding-go-debug-001",
            language="go",
            task_type="debugging",
            prompt=(
                "This goroutine leaks. Fix it:\n\n"
                "```go\ngo func() {\n  for v := range ch {\n    fmt.Println(v)\n  }\n}()\n``` "
                "Caller never closes ch."
            ),
            ground_truth="context",
            skills=["debugging", "goroutines"],
        ),
        _task(
            task_id="coding-go-debug-002",
            language="go",
            task_type="debugging",
            prompt=(
                "Data race on map. Fix safely:\n\n"
                "```go\nm := map[string]int{}\ngo func() { m[\"a\"] = 1 }()\n"
                "go func() { _ = m[\"a\"] }()\n```"
            ),
            ground_truth="sync.Mutex",
            skills=["debugging", "race"],
        ),
        _task(
            task_id="coding-go-refactor-001",
            language="go",
            task_type="refactor",
            prompt=(
                "Refactor nested error checks using early returns:\n\n"
                "```go\nif err == nil {\n  if user != nil {\n    return user.Name, nil\n  }\n}\n"
                "return \"\", err\n```"
            ),
            ground_truth="if err != nil",
            skills=["refactor"],
        ),
        _task(
            task_id="coding-go-testgen-001",
            language="go",
            task_type="test_generation",
            prompt="Write table-driven Go tests for `func Clamp(n, min, max int) int`.",
            ground_truth="t.Run",
            skills=["testing"],
        ),
        _task(
            task_id="coding-go-review-001",
            language="go",
            task_type="code_review",
            prompt=(
                "Review for correctness:\n\n"
                "```go\ndefer resp.Body.Close()\nbody, _ := io.ReadAll(resp.Body)\n``` "
                "in an HTTP client helper that ignores errors."
            ),
            ground_truth="error",
            skills=["review"],
        ),
        _task(
            task_id="coding-go-explain-001",
            language="go",
            task_type="explanation",
            prompt="Explain Go interfaces vs generics. When prefer each?",
            ground_truth="interface",
            skills=["explanation"],
        ),
        _task(
            task_id="coding-go-docs-001",
            language="go",
            task_type="documentation",
            prompt="Write Go doc comments for an exported `Package Router` and `func Route`.",
            ground_truth="Package",
            skills=["documentation"],
        ),
    ]


def _rust_tasks() -> list[TaskSample]:
    return [
        _task(
            task_id="coding-rust-codegen-001",
            language="rust",
            task_type="code_generation",
            prompt=(
                "Write `fn median(mut xs: Vec<i32>) -> Option<f64>` returning None for empty input."
            ),
            ground_truth="Option<f64>",
            skills=["rust", "codegen"],
        ),
        _task(
            task_id="coding-rust-codegen-002",
            language="rust",
            task_type="code_generation",
            prompt="Implement a generic `fn first_ok<T, E>(items: Vec<Result<T, E>>) -> Option<T>`.",
            ground_truth="Ok(v)",
            skills=["rust", "generics"],
        ),
        _task(
            task_id="coding-rust-codegen-003",
            language="rust",
            task_type="code_generation",
            prompt="Write a Rust CLI that reads stdin lines and prints unique lines using a HashSet.",
            ground_truth="HashSet",
            skills=["rust", "cli"],
        ),
        _task(
            task_id="coding-rust-debug-001",
            language="rust",
            task_type="debugging",
            prompt=(
                "This won't compile due to borrow checker. Fix with minimal changes:\n\n"
                "```rust\nfn push_and_get(v: &mut Vec<String>) -> &String {\n"
                "    v.push(\"x\".into());\n    &v[0]\n}\n```"
            ),
            ground_truth="borrow",
            skills=["debugging", "ownership"],
        ),
        _task(
            task_id="coding-rust-debug-002",
            language="rust",
            task_type="debugging",
            prompt=(
                "Fix the lifetime error conceptually and show corrected signature:\n\n"
                "```rust\nfn longest(x: &str, y: &str) -> &str {\n"
                "    if x.len() > y.len() { x } else { y }\n}\n```"
            ),
            ground_truth="lifetime",
            skills=["debugging", "lifetimes"],
        ),
        _task(
            task_id="coding-rust-refactor-001",
            language="rust",
            task_type="refactor",
            prompt=(
                "Refactor nested match on Result into `?` style where appropriate:\n\n"
                "```rust\nmatch fs::read_to_string(path) {\n"
                "  Ok(s) => match s.parse::<i32>() { Ok(n) => Ok(n), Err(e) => Err(e.into()) },\n"
                "  Err(e) => Err(e.into()),\n}\n```"
            ),
            ground_truth="?",
            skills=["refactor"],
        ),
        _task(
            task_id="coding-rust-testgen-001",
            language="rust",
            task_type="test_generation",
            prompt="Write Rust unit tests module for `fn is_even(n: i32) -> bool`.",
            ground_truth="#[test]",
            skills=["testing"],
        ),
        _task(
            task_id="coding-rust-review-001",
            language="rust",
            task_type="code_review",
            prompt=(
                "Review unsafe usage:\n\n"
                "```rust\nunsafe { *ptr.add(i) }\n``` "
                "without documented invariants."
            ),
            ground_truth="unsafe",
            skills=["review", "safety"],
        ),
        _task(
            task_id="coding-rust-explain-001",
            language="rust",
            task_type="explanation",
            prompt="Explain Send vs Sync in Rust with one example type for each.",
            ground_truth="Send",
            skills=["explanation"],
        ),
        _task(
            task_id="coding-rust-docs-001",
            language="rust",
            task_type="documentation",
            prompt="Write rustdoc for a public struct `Router` including examples section.",
            ground_truth="```",
            skills=["documentation"],
        ),
    ]


def _sql_tasks() -> list[TaskSample]:
    return [
        _task(
            task_id="coding-sql-query-001",
            language="sql",
            task_type="code_generation",
            prompt=(
                "Tables: orders(id, user_id, amount, created_at). Return each user's total spend "
                "for the last 30 days, ordered by total descending."
            ),
            ground_truth="GROUP BY user_id",
            skills=["sql"],
        ),
        _task(
            task_id="coding-sql-query-002",
            language="sql",
            task_type="code_generation",
            prompt=(
                "users(id, name), orders(id, user_id, amount). Write SQL for users with no orders."
            ),
            ground_truth="LEFT JOIN",
            skills=["sql"],
        ),
        _task(
            task_id="coding-sql-query-003",
            language="sql",
            task_type="code_generation",
            prompt=(
                "Write a window query: for each order, show amount and running total per user "
                "ordered by created_at."
            ),
            ground_truth="SUM(amount) OVER",
            skills=["sql", "windows"],
        ),
        _task(
            task_id="coding-sql-query-004",
            language="sql",
            task_type="code_generation",
            prompt=(
                "Deduplicate rows keeping the latest by updated_at using ROW_NUMBER()."
            ),
            ground_truth="ROW_NUMBER()",
            skills=["sql"],
        ),
        _task(
            task_id="coding-sql-debug-001",
            language="sql",
            task_type="debugging",
            prompt=(
                "This query double-counts. Explain why and fix:\n\n"
                "SELECT u.id, SUM(o.amount), COUNT(i.id)\n"
                "FROM users u\nJOIN orders o ON o.user_id=u.id\n"
                "JOIN items i ON i.order_id=o.id\nGROUP BY u.id;"
            ),
            ground_truth="JOIN",
            skills=["debugging", "sql"],
        ),
        _task(
            task_id="coding-sql-review-001",
            language="sql",
            task_type="code_review",
            prompt=(
                "Review for injection and index use:\n\n"
                "EXECUTE 'SELECT * FROM users WHERE name = ''' || user_input || '''';"
            ),
            ground_truth="injection",
            skills=["security", "sql"],
        ),
        _task(
            task_id="coding-sql-explain-001",
            language="sql",
            task_type="explanation",
            prompt="Explain when to use EXISTS vs IN for semi-joins. Give an example.",
            ground_truth="EXISTS",
            skills=["explanation"],
        ),
        _task(
            task_id="coding-sql-refactor-001",
            language="sql",
            task_type="refactor",
            prompt=(
                "Rewrite correlated subquery as a JOIN:\n\n"
                "SELECT * FROM orders o WHERE amount > ("
                "SELECT AVG(amount) FROM orders WHERE user_id = o.user_id);"
            ),
            ground_truth="JOIN",
            skills=["refactor", "sql"],
        ),
        _task(
            task_id="coding-sql-docs-001",
            language="sql",
            task_type="documentation",
            prompt=(
                "Document a warehouse schema for events(user_id, event_name, ts, props jsonb): "
                "grain, keys, and example queries."
            ),
            ground_truth="grain",
            skills=["documentation"],
        ),
        _task(
            task_id="coding-sql-arch-001",
            language="sql",
            task_type="architecture",
            prompt=(
                "Propose indexes for a high-read orders table filtered by user_id and created_at range."
            ),
            ground_truth="INDEX",
            skills=["architecture", "performance"],
        ),
    ]


def load_coding_task_samples() -> list[TaskSample]:
    """Return the built-in multi-task / multi-language coding benchmark."""
    samples = [
        *_python_tasks(),
        *_typescript_tasks(),
        *_go_tasks(),
        *_rust_tasks(),
        *_sql_tasks(),
    ]
    logger.info(
        "Loaded %d built-in coding tasks (langs=%s)",
        len(samples),
        sorted({s.language for s in samples}),
    )
    return samples
