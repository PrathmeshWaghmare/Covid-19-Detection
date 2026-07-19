from flask import Flask, render_template

app = Flask(__name__, template_folder='templates')

@app.route('/')
def index():
    return render_template('camera.html')
 
@app.route('/webrtc')
def webrtc():
    return render_template('webrtc.html')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
