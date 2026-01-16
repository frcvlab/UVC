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
#
# Modified for multiple drones 

import numpy as np
import time
import random
import multiprocessing as mp
import csv
import DroneHoming2 as homing
import DroneGazebo2 as gz


charge1=(1.64 , -0.32, 0.1)
charge2=(1.64 , 0.467, 0.1)
top=(0,0,1.6)
#
#

# initialize the drones and the scheduler
# global charging_flags set to false
# global top_clear flags set to false
# global active flags set to false

 

def dummy(glock,dlock,tlock,number,numReps):
 print(f"Drone UAV{number}: Dummied out, will not fly.")
 return

# Drone function 
# Takes off, goes to top, resets top clear, circles down
# sets top clear when down far enoug
# when close to ground goes to charging and sets charge flag clear active flag

def flightpath(glock,dlock,tlock,number,numReps):

  drone = drones[number-1]
  if not drone.initFlag:
    print(f"Drone UAV{number}: Initializing")
    drone.initDrone(number)
    drone.takeoff()
    
  reps=0
  while reps<numReps:
    print(f"Drone UAV{number}: Waiting for authorization to start [reps={reps}]")
    glock.acquire() # wait for it
    spiral(dlock,tlock,number)
    reps=reps+1
    
  return


def spiral(dlock,tlock,number): 
  global  drones
  
  drone = drones[number-1]
    
  gz.setModelNumber(number)
  gz.poseModelState(top[0],top[1],top[2],1.6)
  print(f"Drone UAV{number}: At top and descending")
 

  r = 1.0
  vy = 0.2
  w =  -vy/r
  
  tt = abs(2*3.14159/w)
  delH =  0.3 # 0.6 #0.1
  vz =  -delH/tt
  closeToGround = 0.2

  msg = homing.initMsg()
  msg = homing.fillMsg(msg,0,vy,vz,0,0,w)
  drone.cmd_pub.publish(msg)
  
  t=0.0
  topFlag=True
  while drone.gZ>closeToGround:
    if topFlag and drone.gZ<1.0:
      tlock.release() 
      topFlag=False
      print(f"Drone UAV{number}: is clear of top ")
      
    t = t+0.25
    drone.displayCamera()
    homing.rospy.sleep(0.25)

  print(f"Drone UAV{number}: At bottom")

  msg = homing.fillMsg(msg,0,0,0,0,0,0)
  drone.cmd_pub.publish(msg)
  
  gz.setModelNumber(number)
  print(f"Drone UAV{number}: Charging")
  if number==1:
    gz.poseModelState(charge1[0],charge1[1],charge1[2]+0.1,1.57)
  else:
    gz.poseModelState(charge2[0],charge2[1],charge2[2]+0.1,1.57)
  
  time.sleep(30)
  print(f"Drone UAV{number}: Charging done, signalling ready")
  dlock.release()
  
  return 


  
#schedule function
# makes two threads
# set first non-active drone active and start
# waits until this drone is clear
# set next non-active  drone active

def scheduler():
  # make two threads 
  
  d1lock = mp.Lock() # is the drone active or waiting
  d2lock = mp.Lock() # is the drone active or waiting
  g1lock = mp.Lock() # can the drone proceed
  g2lock = mp.Lock() # can the drone proceed
  toplock = mp.Lock() # has the current drone passed the top
  #number of scheduler loops
  n,N=0,10
  
  t1 = mp.Process(target=flightpath,args=(g1lock,d1lock,toplock,1,N-1,))
  t2 = mp.Process(target=flightpath,args=(g2lock,d2lock,toplock,2,N-1,))
  jobs = [ t1,t2 ]
  jobNums = [0,1]
  dlocks = [d1lock, d2lock]
  glocks = [g1lock, g2lock]
  
  for d in jobNums:
    glocks[d].acquire()
    jobs[d].start() # will pause on glock if
  
  time.sleep(10)
  print("\n Jobs started, Pausing now, enter anything to continue")
  ch = input()

  
  while n<N: # schedule loop
    # find a non active drone
    current = None
    print("Scheduler: select next drone.")
    
    while current is None:
      if dlocks[0].acquire(block=False):
        current,other = 0,1
      elif dlocks[1].acquire(block=False):
        current,other = 1,0 
        
    print("Scheduler: next drone will be UAV",current+1)
    
    # wait for the top to be clear
    print("Waiting for drone UAV",other+1," to clear top")
    toplock.acquire()
    
    # start the drone
    print(f"Scheduler: Top is now clear, authorizing next drone UAV{current+1}")
    glocks[current].release()
    n += 1
  print("Scheduler ending")
  for d in jobNums:
    jobs[d].join() # coordinate ending
  return


#-----------------------MAIN -----------------

print("Multi Drone swirl experiment")
drones = [ homing.homingDrone(1), homing.homingDrone(2) ]


time.sleep(5)
print("Scheduling will start now...")

scheduler()



