// Single-member replica set (mongot syncs from the oplog) plus the user mongot authenticates as.
try {
  rs.status();
} catch (e) {
  rs.initiate({ _id: "rs0", members: [{ _id: 0, host: "mongod:27017" }] });
}
while (!db.hello().isWritablePrimary) sleep(200);

const admin = db.getSiblingDB("admin");
if (!admin.getUser("mongotUser")) {
  admin.createUser({ user: "mongotUser", pwd: "mongotpassword", roles: [{ role: "searchCoordinator", db: "admin" }] });
}
print("replica set rs0 ready; mongotUser present");
