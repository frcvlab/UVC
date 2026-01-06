#
# Test the CEBLAB drone topic interface by duplicating some of their keyboard commands
# 
# Further test the drone homing algorithm
# Modified to allow for multiple drones

import rospy
import math
from collections import deque
import numpy as np
#
# set up all the topics
#
# ROS message definitions
#
from std_msgs.msg import Empty, Bool
from geometry_msgs.msg import TwistStamped      # ROS Twist message
from nav_msgs.msg import Odometry        # ROS Pose message
from sensor_msgs.msg import LaserScan    # ROS laser msg
from sensor_msgs.msg import PointCloud2, PointField
from tf.transformations import quaternion_about_axis, euler_from_quaternion
#
# OpenCV module
#
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
#
#
import M_ALV2 as malv
#
#

cameraImage = Image()
depthImage =  None
depthPoints=None
cvbridge =  CvBridge()
gX,gY,gZ,gYaw = 0,0,0,0
minHeight = 1.0 # floor the drone never flies below
maxHeight = 20 # ceiling the drone never flies above

AllDrones=[1,2] # allow this many drones
modelname = "UAV1" # default model is number 1

def setFloor(h):
  global minHeight
  minHeight=h
  print(f'Drone floor is now {h}')
  return

def setCeiling(h):
  global maxHeight
  maxHeight=h
  print(f'Drone ceiling is now {h}')
  return

# sign of number
def sign(x):
  return int(x/abs(x)) if x!=0 else 0

# Image callback, and display drone RGB camera
def callbackCamera(img):
  global cameraImage
  cameraImage = cvbridge.imgmsg_to_cv2(img, "bgr8")
  return

# Image callback, and display drone RGB camera
def callbackDepth(img):
  global depthImage
  depthImage = cvbridge.imgmsg_to_cv2(img, "passthrough")
  return

# Image callback, and display drone RGB camera
def callbackDepthpoints(pcd):
  global depthPoints
  depthPoints = pcd
  return

#Odometry callback
def callbackOdom(msg):
  global gX,gY,gZ, gYaw
  orient = msg.pose.pose.orientation
  quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
  (roll,pitch,yaw)=euler_from_quaternion(quat)
  gX = msg.pose.pose.position.x
  gY = msg.pose.pose.position.y
  gZ = msg.pose.pose.position.z
  gYaw = yaw
  return 
  
#--------------------MAIN EXPORTED FUNCTIONS ---------------------
  
  
#load home information 
# convention rootname.jpg is color image and
# rootnameDepth.png is depth image

def setHome(rootname):
  global cameraImage,depthImage,bot
  home = cv2.imread("./"+rootname+".jpg")
  depth =  cv2.imread("./"+rootname+"Depth.png",cv2.IMREAD_UNCHANGED) 
  bot.cameraImage=cameraImage
  bot.depthImage =depthImage
  bot.setHome(home,depth,threshold=35,method=0)
  print(modelname+" Home set: ",rootname)
  return

# issue a takeoff command

def takeoff():
  takeoff_pub.publish(Empty())
  rospy.loginfo(modelname+" taking off")
  return

# issue a land command

def land():
  land_pub.publish(Empty())
  rospy.loginfo(modelname+" landing")
  return

#
# do homing in X, Z and Yaw
#

def initMsg():
  msg=TwistStamped()
  msg.header.frame_id="base_link"
  msg.header.stamp = rospy.Time.now()
  return msg
   
def fillMsg(msg, x=0,y=0,z=0,rx=0,ry=0,rz=0):
  msg.twist.linear.x  = x
  msg.twist.linear.y  = y
  msg.twist.linear.z  = z
  msg.twist.angular.x  = rx
  msg.twist.angular.y  = ry
  msg.twist.angular.z  = rz
  return msg

      
      
def startHoming(rootname="",display=True):
  if len(rootname)>0:
    setHome(rootname)
    rospy.loginfo(modelname+" Home image set at start of homing "+rootname)
  else:
    rospy.loginfo(modelname+" Previously set home image being used for homing")
  done=False
  term=False
  doneCtr=0
  v1,v2 = 0.0,0.0
  w1,w2 = 0.0,0.0
  maxva= 0.05
  maxwa= 0.05
  maxv = 1.5
  maxw = 1.5
  tolb = 0.5
  #toliy = 30
  told = 2.0
  tolCnt=6
  termCnt=2
  im = np.full(depthImage.shape,0,np.uint16)
  track=[(gX,gY,gZ)]
  success=True
  termCtr=0
  while not done:
    # set up camera imager in dummy ALBbot
    bot.cameraImage = cameraImage
    bot.depthImage  = depthImage
    ret,iv = bot.getReturnALV(method=0)
    if ret is None:
      rospy.loginfo("No features detected")
      doneCtr += 1
      done = doneCtr>tolCnt # loss of target termination
      if done:
        success=False 
      msg=initMsg()
      msg=fillMsg(msg,rz=-0.1)
      cmd_pub.publish(msg)
      continue
    else:
      doneCtr = 0 # once we start to get features again
    term = abs(ret.bearing) <= tolb and abs(ret.depth) <= told # abs(ret.image_y) <= toliy
    if term: 
       termCtr += 1
    done = termCtr>termCnt # within range for a few cycles
    # get ready to send the next velocity command
    #v1 = -1 * 0.01 * (abs(ret.image_y)-toliy) * sign(ret.image_y)
    v1 =      0.03 * (abs(ret.depth)) * sign(ret.depth)
    w1 =      0.01 * (abs(ret.bearing))  * sign(ret.bearing)
    vz = -1 * 0.005 * (abs(ret.image_y))  * sign(ret.image_y)
    # check for max acceleration, to avoid tilting
    if abs(v2-v1) > maxva:
      v1 = v2 + maxva * sign(v1)
    if abs(w2-w1) > maxwa:
      w1 = w2 + maxwa * sign(w1)
    # allow the velocity to saturate
    if v1 > maxv:
      v1 = maxv
    elif v1 < -maxv:
      v1 = -maxv
    if w1 > maxw:
      w1 = maxw
    elif w1 < -maxw:
      w1 =  -maxw
    # send the command
    msg=initMsg()
    if display:
        print(f'v={round(v1,2)} w={round(w1,2)}    rb={round(ret.bearing,2)} riy={round(ret.image_y,2)} d={round(ret.depth,2)}')
    if not done:
      msg = fillMsg(msg,x=v1,rz=w1)
      if (gZ>minHeight and vz<0) or (gZ<maxHeight and vz>0):
        msg.twist.linear.z = vz
    else:
      msg=fillMsg(msg)
    cmd_pub.publish(msg)
    v2,w2=v1,w1
    track.append( (gX,gY,gZ) ) 
    if display: #view the progress of the drone
      cv2.imshow(modelname+" UAV Camera", cv2.resize(cameraImage,(320,240)))
      im=cv2.normalize(depthImage,None,alpha=0,beta=1,norm_type=cv2.NORM_MINMAX)
      #im8 = (im*255).astype(np.uint8)
      cv2.imshow(modelname+" UAV Depth", cv2.resize( im, (320,240)) )
      cv2.waitKey(10)
    #end while
  rospy.loginfo("Done: success="+str(success))
  return success,track
  


def displayCamera():
  cv2.imshow(modelname+" UAV Camera", cv2.resize(cameraImage,(320,240)))
  im=cv2.normalize(depthImage,None,alpha=0,beta=1,norm_type=cv2.NORM_MINMAX)
  #im8 = (im*255).astype(np.uint8)
  cv2.imshow("UAV Depth", cv2.resize( im, (320,240)) )
  cv2.waitKey(10)
  return

#
#------------------------------------
# M A I N 
#
def initDrone(number):
    global modelname
    if not number in AllDrones:
        print("N0 such drone ",number)
        return False
    modelname = "UAV"+str(number)
    rospy.loginfo("CEB Drone Homing Node will be loaded for "+modelname)
    #rospy.on_shutdown(callbackShutdown)

    rospy.init_node("CEBDroneHoming"+str(number),anonymous=False)

    takeoff_pub = rospy.Publisher(modelname+"/CERLAB/quadcopter/takeoff",Empty,queue_size=1)
    land_pub =  rospy.Publisher(modelname+"/CERLAB/quadcopter/land",Empty,queue_size=1)
    cmd_pub = rospy.Publisher(modelname+"/CERLAB/quadcopter/cmd_vel", TwistStamped, queue_size=1)
    
    odom_sub = rospy.Subscriber(modelname+"/CERLAB/quadcopter/odom",Odometry,callbackOdom)
    cv2.namedWindow(modelname+" UAV Camera",cv2.WINDOW_AUTOSIZE)
    image_sub = rospy.Subscriber(modelname+"/camera/color/image_raw",Image,callbackCamera)
    #print("Image sub:",image_sub)
    cv2.namedWindow(modelname+" UAV Depth",cv2.WINDOW_AUTOSIZE)
    depth_sub = rospy.Subscriber(modelname+"/camera/depth/image_raw",Image,callbackDepth)
    #print("Depth sub:",depth_sub)
    depthpcd_sub = rospy.Subscriber(modelname+"/camera/depth/points",PointCloud2,callbackDepthpoints)
    
    bot = malv.ALVbot("Dummy")
    
    print(modelname+": Drone Homing Module loaded and initialized ")
    return True


