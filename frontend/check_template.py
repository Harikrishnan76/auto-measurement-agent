import os
from app import app
print('app.template_folder =', app.template_folder)
path = os.path.join(app.template_folder, 'capture.html')
print('expected path:', path)
print('exists:', os.path.exists(path))
from jinja2 import TemplateNotFound
try:
    with app.app_context():
        tpl = app.jinja_env.get_or_select_template('capture.html')
    print('jinja can load template: OK')
except TemplateNotFound as e:
    print('jinja error:', e)
except Exception as e:
    print('other error:', e)
