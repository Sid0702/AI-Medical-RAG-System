"""Command line: `python -m medical_rag.accounts create EMAIL --admin`.

Passwords are typed at a prompt, never given as arguments, which would leave them in the
shell history.
"""

import argparse
import getpass
import sys

from medical_rag.accounts.service import AccountService, Role
from medical_rag.core.errors import AppError
from medical_rag.core.settings import get_settings
from medical_rag.storage.database import create_database_engine, create_session_factory


def _new_password() -> str:
    password = getpass.getpass("New password: ")
    if password != getpass.getpass("Repeat it: "):
        raise SystemExit("The passwords differ.")
    return password


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m medical_rag.accounts")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="add an account")
    create.add_argument("email")
    create.add_argument("--name", default="")
    create.add_argument("--admin", action="store_true")
    commands.add_parser("reset-password", help="set a new password").add_argument("email")
    commands.add_parser("list", help="show all accounts")
    arguments = parser.parse_args()

    settings = get_settings()
    sessions = create_session_factory(create_database_engine(settings.database_url))
    accounts = AccountService(settings, sessions)
    try:
        if arguments.command == "list":
            for user in accounts.users():
                print(f"{user.email}  {user.role}  {'active' if user.is_active else 'disabled'}")
        elif arguments.command == "create":
            role: Role = "admin" if arguments.admin else "user"
            accounts.create(None, arguments.email, arguments.name, _new_password(), role)
            print("Account created.")
        else:
            user = accounts.find(arguments.email)
            accounts.update(None, user.id, password=_new_password())
            print("Password changed. All sign-ins of this account have ended.")
    except AppError as error:
        print(error.message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
