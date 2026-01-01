#
#
# Drone SWIRL program
# Drone starts at top of tomatoa plant
# and descends in a spiral.
# Lands when close enough to ground
#
# Uses DroneGazebo and DroneHoming
#
# delH             controls how much vertical drop is in one loop 
# closeToGround    controls how close to the ground before landing
# top              coordinates of the 'top' point to begin at

import numpy as np
import time
import random
import csv
import DroneHoming as homing
import DroneGazebo as gz


charge=(-0.27,-10.0,0.5)
top=(0,0,1.8)
#
#
homing.takeoff()
time.sleep(5)
print("Drone swirl experiment")

gz.poseModelState(top[0],top[1],top[2],1.6)
print("At top, enter anything to continue..")
ch = input()
print("At top, starting down")

r = 1.0
vy = 0.2
w =  -vy/r

tt = abs(2*3.14159/w)
delH = 0.1
vz =  -delH/tt
closeToGround = 0.1

msg = homing.initMsg()
msg = homing.fillMsg(msg,0,vy,vz,0,0,w)
homing.cmd_pub.publish(msg)
  
t=0.0
while homing.gZ>closeToGround:
  t = t+0.25
  homing.displayCamera()
  homing.rospy.sleep(0.25)


print("Done")

msg = homing.fillMsg(msg,0,0,0,0,0,0)
homing.cmd_pub.publish(msg)




