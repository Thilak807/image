from flask import Blueprint, redirect, render_template, url_for


main_bp = Blueprint("main", __name__)


@main_bp.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@main_bp.route("/reset", methods=["GET"])
def reset():
    return redirect(url_for("main.index"))
