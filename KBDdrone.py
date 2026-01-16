#
# Test the CEBLAB drone topic interface by duplicating some of their keyboard commands
# 
# Further test the drone homing algorithm
#
# Test the control of multiple drones, using command line argument
#
import sys # command line arguments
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
cvbridge =  CvBridge()
gX,gY,gZ = 0,0,0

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

#Odometry callback
def callbackOdom(msg):
  global gX,gY,gZ
  gX = msg.pose.pose.position.x
  gY = msg.pose.pose.position.y
  gZ = msg.pose.pose.position.z
  return 

#
#------------------------------------
# M A I N 
#

AllDrones = [1,2] # only these drones allowed
number=1
if len(sys.argv)<2:
    modelname = "/UAV1" # UAV is the generic model name 
else:
    number = int(sys.argv[1])
    if not number in AllDrones:
        print("No such drone number ",number)
        print("Usage: python3 KBDdrone.py <drone number>")
        exit()
    modelname = "/UAV"+str(number)

print("\nCEB Drone Test Starting for model ",modelname)
#rospy.on_shutdown(callbackShutdown)

rospy.init_node("CEBDronetest"+str(number),anonymous=False)

takeoff_pub = rospy.Publisher(modelname+"/CERLAB/quadcopter/takeoff",Empty,queue_size=1)
land_pub    = rospy.Publisher(modelname+"/CERLAB/quadcopter/land",Empty,queue_size=1)
cmd_pub     = rospy.Publisher(modelname+"/CERLAB/quadcopter/cmd_vel", TwistStamped, queue_size=1)
odom_sub    = rospy.Subscriber(modelname+"/CERLAB/quadcopter/odom",Odometry,callbackOdom)

cv2.namedWindow(modelname+" Camera",cv2.WINDOW_AUTOSIZE)
image_sub = rospy.Subscriber(modelname+"/camera_ir/camera/color/image_raw",Image,callbackCamera)
#print("Image sub:",image_sub)
cv2.namedWindow(modelname+" Depth",cv2.WINDOW_AUTOSIZE)
depth_sub = rospy.Subscriber(modelname+"/camera_ir/camera/depth/image_raw",Image,callbackDepth)
#print("Depth sub:",depth_sub)

bot = malv.ALVbot("Dummy")
print("KBD: Topics, ALVbot set")

#preload home
home = cv2.imread("./houseHome.jpg")
depth =  cv2.imread("./houseHomeDepth.png",cv2.IMREAD_UNCHANGED) 
bot.cameraImage=cameraImage
bot.depthImage =depth
bot.setHome(home,depth,threshold=35,method=0)

print("KBD: home info set")

key = input(modelname+": Enter T L  -  Up Dn  - Ifor Jbck   Hlft Krgt    Pcamera Save Go Quit: ")
while key != "Q":
  #
  print("P=",round(gX,2),round(gY,2),round(gZ,2))
  # print some homing related metrics
  bot.cameraImage = cameraImage
  bot.depthImage  = depthImage
  ret,iv = bot.getReturnALV(method=0)
  if not ret is None:
    print(f'bearing {ret.bearing} imagey {ret.image_y} depth{ret.depth}')
  #
  if key=="G": # Homing test
    home = cv2.imread("./houseHome.jpg")
    depth = cv2.imread("./houseHomeDepth.png",cv2.IMREAD_UNCHANGED)
    bot.cameraImage=cameraImage
    bot.depthImage =depth
    bot.setHome(home,depth,threshold=35,method=0)
    rospy.loginfo("Home image set")
    done=False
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
    tolCnt=5
    im = np.full(depthImage.shape,0,np.uint16)
    while not done:
      # set up camera imager in dummy ALBbot
      bot.cameraImage = cameraImage
      bot.depthImage  = depthImage
      ret,iv = bot.getReturnALV(method=0)
      if ret is None:
        rospy.loginfo("No features detected")
        doneCtr += 1
        done = doneCtr>tolCnt # loss of target termination
        continue
      done = abs(ret.bearing) <= tolb and abs(ret.depth) <= told # abs(ret.image_y) <= toliy
      # get ready to send the next velocity command
      #v1 = -1 * 0.01 * (abs(ret.image_y)-toliy) * sign(ret.image_y)
      v1 =      0.05 * (abs(ret.depth)) * sign(ret.depth)
      w1 =      0.01 * (abs(ret.bearing))  * sign(ret.bearing)
      vz = -1 * 0.01 * (abs(ret.image_y))  * sign(ret.image_y)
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
      msg=TwistStamped()
      msg.header.frame_id="base_link"
      msg.header.stamp = rospy.Time.now()
      print(f'v={round(v1,2)} w={round(w1,2)}    rb={ret.bearing} riy={ret.image_y} d={ret.depth}')
      if not done:
        msg.twist.linear.x =  v1 # 0.6*v1+0.4*v2
        msg.twist.angular.z = w1 # 0.6*w1+0.4*w2
        msg.twist.linear.z = 0.0
        if gZ>1.0:
          msg.twist.linear.z = vz
      else:
        msg.twist.linear.x = 0.0
        msg.twist.linear.z = 0.0
        msg.twist.angular.z = 0.0
      cmd_pub.publish(msg)
      v2,w2=v1,w1
      cv2.imshow("UAV Camera", cv2.resize(cameraImage,(320,240)))
      im=cv2.normalize(depthImage,None,alpha=0,beta=1,norm_type=cv2.NORM_MINMAX)
      #im8 = (im*255).astype(np.uint8)
      cv2.imshow("UAV Depth", cv2.resize( im, (320,240)) )
      cv2.waitKey(10)
      #end while
    rospy.loginfo("Done.")
  elif key=="P":
      cv2.imshow(modelname+" Camera", cv2.resize(cameraImage,(320,240)))
      im=cv2.normalize(depthImage,None,alpha=0,beta=1,norm_type=cv2.NORM_MINMAX)
      #im8 = (im*255).astype(np.uint8)
      cv2.imshow(modelname+" Depth", cv2.resize( im, (320,240)) )
      cv2.waitKey(10)
  elif key=="T":
    takeoff_pub.publish(Empty())
    rospy.loginfo(modelname+" taking off")
  elif key=="L":
    land_pub.publish(Empty())
    rospy.loginfo(modelname+" landing")
  elif key=="U":
    msg=TwistStamped()
    msg.header.frame_id="base_link"
    msg.header.stamp = rospy.Time.now()
    msg.twist.linear.z = 0.8
    cmd_pub.publish(msg)
    rospy.loginfo(modelname+" Rising")
  elif key=="D":
    msg=TwistStamped()
    msg.header.frame_id="base_link"
    msg.header.stamp = rospy.Time.now()
    msg.twist.linear.z = -0.8
    cmd_pub.publish(msg)
    rospy.loginfo(modelname+" Falling")
  elif key=="S":
    print("RGB:  ",cameraImage.size,cameraImage.shape,cameraImage.dtype)
    print("Depth:",depthImage.size,depthImage.shape,depthImage.dtype)
    im=cv2.normalize(depthImage,None,alpha=0,beta=1,norm_type=cv2.NORM_MINMAX)
    im8 = (im*255).astype(np.uint8)
    print("Depth8:",im8.size,im8.shape,im8.dtype)
    cv2.imwrite("droneImage.jpg",cameraImage)
    cv2.imwrite("droneDepth.png",im8)
    rospy.loginfo("Current RGB and Depth image written to file")
  elif key=="I":
    msg=TwistStamped()
    msg.header.frame_id="base_link"
    msg.header.stamp = rospy.Time.now()
    msg.twist.linear.x = 0.8
    cmd_pub.publish(msg)
    rospy.loginfo("Forwards")
  elif key=="J":
    msg=TwistStamped()
    msg.header.frame_id="base_link"
    msg.header.stamp = rospy.Time.now()
    msg.twist.linear.x = -0.8
    cmd_pub.publish(msg)
    rospy.loginfo("backwards")
  elif key=="H":
    msg=TwistStamped()
    msg.header.frame_id="base_link"
    msg.header.stamp = rospy.Time.now()
    msg.twist.angular.z = 0.2
    cmd_pub.publish(msg)
    rospy.loginfo("Left turn")
  elif key=="K":
    msg=TwistStamped()
    msg.header.frame_id="base_link"
    msg.header.stamp = rospy.Time.now()
    msg.twist.angular.z = -0.2
    cmd_pub.publish(msg)
    rospy.loginfo("Right turn")
    #End of IF cmd statement
  rospy.sleep(0.5)
  msg=TwistStamped()
  msg.header.frame_id="base_link"
  msg.header.stamp = rospy.Time.now()
  msg.twist.linear.x = 0.0
  msg.twist.linear.y = 0.0
  msg.twist.linear.z = 0.0
  msg.twist.angular.x = 0.0
  msg.twist.angular.y = 0.0
  msg.twist.angular.z = 0.0
  cmd_pub.publish(msg)
  key = input(modelname+": Enter T L  -  Up Dn  - Ifor Jbck   Hlft Krgt    Pcamera Save Go Quit: ")
  # End of While 
rospy.loginfo("Exiting")
