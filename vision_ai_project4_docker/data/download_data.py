from roboflow import Roboflow
rf = Roboflow(api_key="OJSCMkFuKXGPWeC9pLoN")
project = rf.workspace("projects-6frka").project("construction-safety-tstld")
version = project.version(1)
dataset = version.download("yolov8")