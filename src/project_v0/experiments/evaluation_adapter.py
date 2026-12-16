from ..trace_run import trace_run

__all__ = ["main", "trace_run"]


def main(argv: list[str] | None = None) -> int:
    from ..trace_job import trace_job

    return trace_job("project_v0", trace_run, argv)
