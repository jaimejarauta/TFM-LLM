import logging


def setup_logging(log_file: str = None, verbose: bool = False):
    """Configure the 'llm_attacks' logger.

    Parameters
    ----------
    log_file : str, optional
        Path for a FileHandler. If None, no file output is created.
    verbose : bool
        If True, StreamHandler uses DEBUG level; otherwise INFO.

    Returns
    -------
    logging.Logger
        The configured 'llm_attacks' root logger.
    """
    logger = logging.getLogger("llm_attacks")
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
        stream_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(file_handler)

    return logger
