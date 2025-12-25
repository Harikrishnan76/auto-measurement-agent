import requests
r = requests.get('http://127.0.0.1:3000/')
print('Status', r.status_code)
text = r.text
start = text.find('const API_BASE')
print(text[start:start+200])
print('\n--- Full snippet ---\n')
print(text[start-80:start+200])
