#
#
#
# GAZEBO interface to set drone positions
#
#
#
import rospy
# ROS message definitions
#
from geometry_msgs.msg import Twist      # ROS Twist message
from nav_msgs.msg import Odometry        # ROS Pose message
from sensor_msgs.msg import LaserScan    # ROS laser msg
from tf.transformations import quaternion_about_axis, euler_from_quaternion
from sensor_msgs.msg import JointState       # ROS DP PTU command
#----------------------------------
# Gazebo back door!
#
referenceFrame = 'world' # ROS world reference frame
modelName = ''           # no default name
#
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetModelState, SetModelState
_get_model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
_set_model_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)

get_model_state = _get_model_state('quadcopter', referenceFrame)
#
#
model_state = ModelState() 
#
print("DRONE Gazebo interface initialized.")
#
def loadModelState():
        global model_state,get_model_state
        model_state = ModelState()
        rospy.wait_for_service('/gazebo/get_model_state')
        model_state.pose = get_model_state.pose
        model_state.twist = get_model_state.twist
        model_state.reference_frame = referenceFrame
        model_state.model_name = 'quadcopter'
        orient = model_state.pose.orientation
        quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
        (roll,pitch,yaw)=euler_from_quaternion(quat)
        #print("loadModelState: ",model_state.pose.position.x,model_state.pose.position.y)
        return yaw



# stores the model pose and orientation to gazebmo
def storeModelState():
        global model_state
        rospy.wait_for_service('/gazebo/set_model_state')
        _set_model_state(model_state)
        #print("storeModelState: ",model_state.pose.position.x,model_state.pose.position.y)
        return

def spinModelState(angle): # angle in radians
        global model_state
        loadModelState() # update the self.model_state variable
        #change the angle
        #model_state.pose.position.x = self.Pose[0]
        #model_state.pose.position.y = self.Pose[1]
        #model_state.pose.position.z = 0.0 # -0.01 #self.Pose[2]
        orient = model_state.pose.orientation
        quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
        (roll,pitch,yaw)=euler_from_quaternion(quat)
        yaw = angle
        quat = quaternion_about_axis(yaw, (0, 0, 1))
        # assumes no roll or tilt
        model_state.pose.orientation.x = quat[0]
        model_state.pose.orientation.y = quat[1]
        model_state.pose.orientation.z = quat[2]
        model_state.pose.orientation.w = quat[3]
        storeModelState() # tell gazebo to do this
        rospy.sleep(1)
        print("spinModelState: ",loadModelState()*(180.0/math.pi))
        return


        
def poseModelState(x,y,z,angle): # angle in radians
        global model_state
        print("poseModelState: ",x,y,z,angle)
        loadModelState() # update the self.model_state variable
        #change the angle
        pos = model_state.pose.position
        pos.x, pos.y, pos.z = x, y, z 
        orient = model_state.pose.orientation
        quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
        (roll,pitch,yaw)=euler_from_quaternion(quat)
        yaw = angle
        quat = quaternion_about_axis(yaw, (0, 0, 1))
        # assumes no roll or tilt
        model_state.pose.orientation.x = quat[0]
        model_state.pose.orientation.y = quat[1]
        model_state.pose.orientation.z = quat[2]
        model_state.pose.orientation.w = quat[3]
        storeModelState() # tell gazebo to do this
        rospy.sleep(1)
        return

    

    #--------------------------------------------------------
