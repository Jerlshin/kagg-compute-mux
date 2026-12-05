from kgx.paths import pin_real_home

pin_real_home()  # before anything touches the Keychain or ~/.kaggle

from kgx.cli import main  # noqa: E402

raise SystemExit(main())
