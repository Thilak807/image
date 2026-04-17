import os

from flask import Flask

from config import Config
from routes.download_routes import download_bp
from routes.main_routes import main_bp
from routes.process_routes import process_bp


def create_app():
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_object(Config)

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)
    os.makedirs(app.instance_path, exist_ok=True)

    app.register_blueprint(main_bp)
    app.register_blueprint(process_bp)
    app.register_blueprint(download_bp)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)